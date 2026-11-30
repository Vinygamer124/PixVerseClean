#!/bin/bash
# Bỏ model nhúng trong project -> tải model từ Hugging Face khi người dùng chọn chế độ.
# Chạy ở thư mục gốc repo:  bash patch-models.sh
set -e
P=app/src/main/java/app/pixverseclean
[ -f $P/Jobs.kt ] || { echo "Chạy script ở thư mục gốc repo (có app/)"; exit 1; }

# ============================================================ ModelStore.kt
cat > $P/ModelStore.kt <<'EOF'
package app.pixverseclean

import android.content.Context
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

/** Quy ước đầu vào/ra của model. norm: 0 = x/255, 1 = [-1,1], 2 = giá trị thô 0..255. */
data class Cfg(val norm: Int, val holeOne: Boolean, val outNorm: Int)

data class ModelSpec(
    val id: String,
    val title: String,
    val file: String,
    val url: String,
    val sizeMb: Int,
    val sha256: String? = null,
    val conv: Cfg? = null,            // null = tự dò quy ước lần đầu
    val disableQdq: Boolean = false
)

object Models {
    private const val HF = "https://huggingface.co/"

    val MIGAN = ModelSpec(
        "migan", "MI-GAN", "migan_pipeline_v2.onnx",
        HF + "andraniksargsyan/migan/resolve/main/migan_pipeline_v2.onnx", 28,
        conv = Cfg(2, false, 2)        // uint8, mask 255 = giữ, 0 = lấp
    )
    val DEEPFILL = ModelSpec(
        "deepfill", "DeepFill v2", "deepfillv2.onnx",
        HF + "ford442/deepfillv2-inpainting/resolve/main/onnx/deepfillv2.onnx", 25
    )
    val LAMA = ModelSpec(
        "lama", "LaMa INT4/INT8", "lama_int4_int8_r4.onnx",
        HF + "othytenk/lama-int4-int8/resolve/main/lama_int4_int8_r4.onnx", 37,
        sha256 = "4e3b78a253eb4abf21896811c928ffa91214b916e5d6ced24cecdd7999b4aaa1",
        conv = Cfg(0, true, 2),        // float [0,1], mask 1 = lấp, ra 0..255
        disableQdq = true
    )
}

/** Tải model về bộ nhớ app (có tiếp tục khi đứt mạng), kiểm SHA-256, cố định shape động -> 512. */
object ModelStore {
    private fun dir(ctx: Context) = File(ctx.filesDir, "models").apply { mkdirs() }
    fun file(ctx: Context, s: ModelSpec) = File(dir(ctx), s.file)
    fun has(ctx: Context, s: ModelSpec) = file(ctx, s).let { it.isFile && it.length() > (1 shl 20) }

    @Synchronized
    fun ensure(ctx: Context, s: ModelSpec, cancelled: () -> Boolean, onProgress: (String, Int) -> Unit): File {
        val f = file(ctx, s)
        if (has(ctx, s)) return f
        val part = File(f.path + ".part")
        var attempt = 0
        while (true) {
            try {
                download(s, part, cancelled, onProgress)
                break
            } catch (e: CancelledException) {
                throw e
            } catch (e: IOException) {
                if (++attempt >= 3) throw e
                onProgress("Mất kết nối, thử lại ($attempt/3)…", 0)
                Thread.sleep(1500L * attempt)
            }
        }
        if (part.length() < (1 shl 20)) { part.delete(); throw IOException("File tải về quá nhỏ") }
        s.sha256?.let { want ->
            onProgress("Kiểm tra ${s.title}…", 100)
            if (!sha256(part).equals(want, ignoreCase = true)) {
                part.delete()
                throw IllegalStateException("SHA-256 của ${s.title} không khớp, đã xoá file tải")
            }
        }
        runCatching { ShapeFix.apply(part, 512) }
        if (!part.renameTo(f)) throw IOException("Không lưu được model")
        return f
    }

    private fun sha256(f: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        f.inputStream().use { ins ->
            val buf = ByteArray(1 shl 16)
            while (true) { val r = ins.read(buf); if (r < 0) break; md.update(buf, 0, r) }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }

    private fun download(s: ModelSpec, part: File, cancelled: () -> Boolean, onProgress: (String, Int) -> Unit) {
        val have = if (part.exists()) part.length() else 0L
        val c = URL(s.url).openConnection() as HttpURLConnection
        try {
            c.connectTimeout = 20000
            c.readTimeout = 30000
            c.instanceFollowRedirects = true
            c.setRequestProperty("User-Agent", "PixVerseClean/1.0")
            if (have > 0) c.setRequestProperty("Range", "bytes=$have-")
            val code = c.responseCode
            if (code == 416) return                       // .part đã đủ
            if (code != 200 && code != 206) throw IOException("HTTP $code")
            val append = code == 206
            val start = if (append) have else 0L
            val len = c.contentLengthLong
            val total = if (len > 0) len + start else s.sizeMb * 1048576L
            c.inputStream.use { ins ->
                FileOutputStream(part, append).use { out ->
                    val buf = ByteArray(64 * 1024)
                    var done = start
                    var last = -1
                    while (true) {
                        if (cancelled()) throw CancelledException()
                        val r = ins.read(buf)
                        if (r < 0) break
                        out.write(buf, 0, r)
                        done += r
                        val pct = (done * 100 / total).toInt().coerceIn(0, 100)
                        if (pct != last) {
                            last = pct
                            onProgress("Đang tải ${s.title}… ${done / 1048576} / ${total / 1048576} MB", pct)
                        }
                    }
                }
            }
        } finally {
            c.disconnect()
        }
    }
}

/**
 * Model tải về hay có H/W động -> NNAPI (GPU/NPU) không chạy được. Ghi đè dim động của đầu vào
 * thành 1 (batch) / 512, bỏ shape đầu ra và value_info để ORT tự suy ra. Không đụng vào trọng số.
 */
object ShapeFix {
    private class F(val num: Int, val wire: Int, val s: Int, val vs: Int, val ve: Int)

    private fun parse(b: ByteArray, from: Int, to: Int): List<F> {
        val r = ArrayList<F>()
        var i = from
        while (i < to) {
            val s = i
            var tag = 0L
            var sh = 0
            while (true) {
                val c = b[i++].toInt() and 0xFF
                tag = tag or ((c and 0x7F).toLong() shl sh)
                sh += 7
                if (c < 0x80) break
            }
            val num = (tag shr 3).toInt()
            val wire = (tag and 7L).toInt()
            when (wire) {
                0 -> {
                    val vs = i
                    while ((b[i++].toInt() and 0x80) != 0) { }
                    r.add(F(num, wire, s, vs, i))
                }
                1 -> { r.add(F(num, wire, s, i, i + 8)); i += 8 }
                5 -> { r.add(F(num, wire, s, i, i + 4)); i += 4 }
                2 -> {
                    var len = 0L
                    var sh2 = 0
                    while (true) {
                        val c = b[i++].toInt() and 0xFF
                        len = len or ((c and 0x7F).toLong() shl sh2)
                        sh2 += 7
                        if (c < 0x80) break
                    }
                    r.add(F(num, wire, s, i, i + len.toInt()))
                    i += len.toInt()
                }
                else -> throw IllegalStateException("protobuf wire $wire")
            }
        }
        return r
    }

    private fun readVar(b: ByteArray, f: F): Long {
        var v = 0L
        var sh = 0
        var i = f.vs
        while (i < f.ve) {
            val c = b[i++].toInt() and 0xFF
            v = v or ((c and 0x7F).toLong() shl sh)
            sh += 7
        }
        return v
    }

    private fun wv(o: ByteArrayOutputStream, n0: Long) {
        var n = n0
        while (true) {
            val c = (n and 0x7F).toInt()
            n = n ushr 7
            if (n != 0L) o.write(c or 0x80) else { o.write(c); return }
        }
    }

    private fun ld(o: ByteArrayOutputStream, field: Int, p: ByteArray) {
        wv(o, (field.toLong() shl 3) or 2L)
        wv(o, p.size.toLong())
        o.write(p)
    }

    /** ValueInfo mới nếu có dim động (và rank 4), null nếu không cần sửa. */
    private fun fixInfo(b: ByteArray, f: F, size: Int, isOutput: Boolean): ByteArray? {
        val vf = parse(b, f.vs, f.ve)
        val nameF = vf.firstOrNull { it.num == 1 } ?: return null
        val typeF = vf.firstOrNull { it.num == 2 } ?: return null
        val ttF = parse(b, typeF.vs, typeF.ve).firstOrNull { it.num == 1 } ?: return null
        val tt = parse(b, ttF.vs, ttF.ve)
        val elemF = tt.firstOrNull { it.num == 1 } ?: return null
        val shapeF = tt.firstOrNull { it.num == 2 } ?: return null
        val dims = parse(b, shapeF.vs, shapeF.ve).filter { it.num == 1 }
        if (dims.size != 4) return null
        val vals = LongArray(4)
        var dyn = false
        for (k in 0 until 4) {
            val df = parse(b, dims[k].vs, dims[k].ve)
            vals[k] = df.firstOrNull { it.num == 1 }?.let { readVar(b, it) } ?: 0L
            if (vals[k] <= 0L) dyn = true
        }
        if (!dyn) return null
        val ttb = ByteArrayOutputStream()
        ttb.write(b, elemF.s, elemF.ve - elemF.s)
        if (!isOutput) {
            val sb = ByteArrayOutputStream()
            for (k in 0 until 4) {
                val v = if (vals[k] > 0L) vals[k] else if (k == 0) 1L else size.toLong()
                val dm = ByteArrayOutputStream()
                wv(dm, 1L shl 3)
                wv(dm, v)
                ld(sb, 1, dm.toByteArray())
            }
            ld(ttb, 2, sb.toByteArray())
        }
        val tpb = ByteArrayOutputStream()
        ld(tpb, 1, ttb.toByteArray())
        val os = ByteArrayOutputStream()
        os.write(b, nameF.s, nameF.ve - nameF.s)
        ld(os, 2, tpb.toByteArray())
        return os.toByteArray()
    }

    /** true nếu đã ghi đè file. */
    fun apply(file: File, size: Int): Boolean {
        val src = file.readBytes()
        val top = parse(src, 0, src.size)
        val graphF = top.firstOrNull { it.num == 7 && it.wire == 2 } ?: return false
        val gFields = parse(src, graphF.vs, graphF.ve)
        val fixed = HashMap<F, ByteArray>()
        for (f in gFields) {
            if ((f.num == 11 || f.num == 12) && f.wire == 2) {
                fixInfo(src, f, size, f.num == 12)?.let { fixed[f] = it }
            }
        }
        if (fixed.isEmpty()) return false
        val g = ByteArrayOutputStream(graphF.ve - graphF.vs)
        for (f in gFields) {
            if (f.num == 13) continue                         // value_info cũ còn dim động
            val nv = fixed[f]
            if (nv != null) ld(g, f.num, nv) else g.write(src, f.s, f.ve - f.s)
        }
        val tmp = File(file.path + ".fix")
        FileOutputStream(tmp).use { out ->
            val head = ByteArrayOutputStream()
            for (f in top) {
                if (f === graphF) {
                    wv(head, (7L shl 3) or 2L)
                    wv(head, g.size().toLong())
                    head.writeTo(out); head.reset()
                    g.writeTo(out)
                } else {
                    out.write(src, f.s, f.ve - f.s)
                }
            }
        }
        if (!tmp.renameTo(file)) { file.delete(); tmp.renameTo(file) }
        return true
    }
}
EOF

# ============================================================ AiModel.kt
cat > $P/AiModel.kt <<'EOF'
package app.pixverseclean

import ai.onnxruntime.NodeInfo
import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import ai.onnxruntime.providers.NNAPIFlags
import android.content.Context
import android.os.SystemClock
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.EnumSet
import kotlin.math.abs
import kotlin.math.roundToInt
import kotlin.math.sin

/**
 * Inpainting AI bằng ONNX Runtime cho MI-GAN / DeepFill v2 / LaMa (file tải từ Hugging Face).
 * Tự đọc đầu vào/ra của model (uint8 hoặc float, NCHW hoặc NHWC, 2 input hoặc ghép kênh),
 * tự dò quy ước chuẩn hoá nếu spec chưa biết, tự chọn backend nhanh nhất (NNAPI GPU/NPU, XNNPACK, CPU).
 */
class AiModel(ctx: Context, val spec: ModelSpec, file: File) : AutoCloseable {

    enum class Backend(val label: String) {
        NNAPI("GPU/NPU · NNAPI"),
        XNNPACK("CPU · XNNPACK"),
        CPU("CPU")
    }

    private enum class Feed { TWO, CAT4, CAT5 }

    @Volatile var broken = false
    var backend: Backend = Backend.CPU
        private set

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private lateinit var session: OrtSession

    private var bound = false
    private var feed = Feed.TWO
    private var imgName = ""
    private var maskName = ""
    private var u8 = false
    private var nhwc = false
    private var outNhwc = false
    private var h = 512
    private var w = 512
    private var outIdx = 0
    private var cfg = Cfg(0, true, 0)

    init {
        val bytes = file.readBytes()
        val prefs = ctx.getSharedPreferences("ai", Context.MODE_PRIVATE)

        val cached = prefs.getString("backend_${spec.id}", null)
            ?.let { n -> Backend.values().firstOrNull { it.name == n } }
        val cachedSession = cached?.let { runCatching { create(bytes, it) }.getOrNull() }

        if (cachedSession != null) {
            session = cachedSession
            backend = cached ?: Backend.CPU
        } else {
            var bestB: Backend? = null
            var bestS: OrtSession? = null
            var bestMs = Long.MAX_VALUE
            for (b in listOf(Backend.NNAPI, Backend.XNNPACK)) {
                val s = runCatching { create(bytes, b) }.getOrNull() ?: continue
                val ms = runCatching { if (!bound) bind(s); bench(s) }.getOrNull()
                if (ms == null) {
                    runCatching { s.close() }
                } else if (ms < bestMs) {
                    runCatching { bestS?.close() }
                    bestB = b; bestS = s; bestMs = ms
                } else {
                    runCatching { s.close() }
                }
            }
            if (bestS == null) {
                bestS = create(bytes, Backend.CPU)
                bestB = Backend.CPU
            }
            session = bestS!!
            backend = bestB!!
            prefs.edit().putString("backend_${spec.id}", backend.name).apply()
        }
        if (!bound) bind(session)

        cfg = spec.conv
            ?: prefs.getString("conv_${spec.id}", null)?.split(",")?.takeIf { it.size == 3 }
                ?.let { Cfg(it[0].toInt(), it[1] == "1", it[2].toInt()) }
            ?: calibrate().also {
                prefs.edit().putString(
                    "conv_${spec.id}", "${it.norm},${if (it.holeOne) 1 else 0},${it.outNorm}"
                ).apply()
            }
    }

    // ------------------------------------------------------------------ session
    private fun create(bytes: ByteArray, b: Backend): OrtSession {
        val o = OrtSession.SessionOptions()
        o.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        if (spec.disableQdq) o.addConfigEntry("session.disable_quant_qdq", "1")
        when (b) {
            Backend.NNAPI -> o.addNnapi(EnumSet.of(NNAPIFlags.USE_FP16, NNAPIFlags.CPU_DISABLED))
            Backend.XNNPACK -> {
                o.setIntraOpNumThreads(THREADS)
                o.addXnnpack(mapOf("intra_op_num_threads" to THREADS.toString()))
            }
            Backend.CPU -> o.setIntraOpNumThreads(THREADS)
        }
        return env.createSession(bytes, o)
    }

    private fun isCh(v: Long) = v == 1L || v == 3L || v == 4L || v == 5L

    private fun bind(s: OrtSession) {
        val ins = s.inputInfo
        fun ti(n: NodeInfo) = n.info as TensorInfo
        var imgShape: LongArray? = null
        if (ins.size == 2) {
            feed = Feed.TWO
            for ((name, ni) in ins) {
                val t = ti(ni)
                val sh = t.shape
                if (sh.size != 4) throw IllegalStateException("Đầu vào rank ${sh.size} chưa hỗ trợ")
                val nh = isCh(sh[3]) && !isCh(sh[1])
                val ch = if (nh) sh[3] else sh[1]
                if (ch == 3L) { imgName = name; imgShape = sh; nhwc = nh; u8 = t.type == OnnxJavaType.UINT8 }
                else if (ch == 1L) maskName = name
            }
            if (imgName.isEmpty() || maskName.isEmpty()) throw IllegalStateException("Không nhận ra input image/mask")
        } else if (ins.size == 1) {
            val (name, ni) = ins.entries.first()
            val t = ti(ni)
            val sh = t.shape
            if (sh.size != 4) throw IllegalStateException("Đầu vào rank ${sh.size} chưa hỗ trợ")
            nhwc = isCh(sh[3]) && !isCh(sh[1])
            val ch = if (nhwc) sh[3] else sh[1]
            feed = when (ch) {
                4L -> Feed.CAT4
                5L -> Feed.CAT5
                else -> throw IllegalStateException("Model 1 input $ch kênh chưa hỗ trợ")
            }
            imgName = name; imgShape = sh
            u8 = t.type == OnnxJavaType.UINT8
            if (u8) throw IllegalStateException("Model uint8 ghép kênh chưa hỗ trợ")
        } else {
            throw IllegalStateException("Model có ${ins.size} input, chưa hỗ trợ")
        }
        val sh = imgShape!!
        val hh = if (nhwc) sh[1] else sh[2]
        val ww = if (nhwc) sh[2] else sh[3]
        h = if (hh > 0) hh.toInt() else 512
        w = if (ww > 0) ww.toInt() else 512

        val outs = s.outputInfo
        outIdx = outs.size - 1
        val os = ti(outs.values.last()).shape
        outNhwc = if (os.size == 4 && os[1] == 3L) false else if (os.size == 4 && os[3] == 3L) true else nhwc
        bound = true
    }

    private fun bench(s: OrtSession): Long {
        val n = w * h
        val rgb = ByteArray(3 * n)
        val hole = ByteArray(n)
        val c = Cfg(if (u8) 2 else 0, true, 0)
        var t = 0L
        repeat(2) {
            val t0 = SystemClock.elapsedRealtime()
            run(s, rgb, hole, c)
            t = SystemClock.elapsedRealtime() - t0
        }
        return t
    }

    // ------------------------------------------------------------------ dữ liệu vào/ra
    private fun idx(ch: Int, p: Int, cnt: Int) = if (nhwc) p * cnt + ch else ch * (w * h) + p

    private fun norm(v: Int, nm: Int): Float = when (nm) {
        0 -> v / 255f
        1 -> v / 127.5f - 1f
        else -> v.toFloat()
    }

    private fun floatTensor(a: FloatArray, shape: LongArray): OnnxTensor {
        val fb = ByteBuffer.allocateDirect(a.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        fb.put(a)
        fb.rewind()
        return OnnxTensor.createTensor(env, fb, shape)
    }

    private fun chanArray(rgb: ByteArray, hole: ByteArray, c: Cfg, ones: Boolean, mask: Boolean): Pair<FloatArray, Int> {
        val n = w * h
        val cnt = 3 + (if (ones) 1 else 0) + (if (mask) 1 else 0)
        val a = FloatArray(cnt * n)
        val hv = if (c.holeOne) 1f else 0f
        for (p in 0 until n) {
            var k = 0
            val hp = hole[p].toInt() != 0
            for (ch in 0 until 3) {
                a[idx(k++, p, cnt)] = if (hp) 0f else norm(rgb[ch * n + p].toInt() and 0xFF, c.norm)
            }
            if (ones) a[idx(k++, p, cnt)] = 1f
            if (mask) a[idx(k++, p, cnt)] = if (hp) hv else 1f - hv
        }
        return a to cnt
    }

    /** rgb: RGB phẳng (3*h*w, 0..255); hole: 1 = vùng lấp. Trả giá trị thô của đầu ra (float). */
    private fun run(s: OrtSession, rgb: ByteArray, hole: ByteArray, c: Cfg): FloatArray {
        val n = w * h
        val feeds = HashMap<String, OnnxTensor>()
        try {
            if (u8) {
                val img = ByteBuffer.allocateDirect(3 * n).order(ByteOrder.nativeOrder())
                for (ch in 0 until 3) for (p in 0 until n) {
                    val v = if (hole[p].toInt() != 0) 0 else rgb[ch * n + p].toInt()
                    img.put(idx(ch, p, 3), v.toByte())
                }
                img.rewind()
                val mk = ByteBuffer.allocateDirect(n).order(ByteOrder.nativeOrder())
                val hv = if (c.holeOne) 255 else 0
                for (p in 0 until n) mk.put(p, (if (hole[p].toInt() != 0) hv else 255 - hv).toByte())
                mk.rewind()
                val ishape = if (nhwc) longArrayOf(1, h.toLong(), w.toLong(), 3) else longArrayOf(1, 3, h.toLong(), w.toLong())
                val mshape = if (nhwc) longArrayOf(1, h.toLong(), w.toLong(), 1) else longArrayOf(1, 1, h.toLong(), w.toLong())
                feeds[imgName] = OnnxTensor.createTensor(env, img, ishape, OnnxJavaType.UINT8)
                feeds[maskName] = OnnxTensor.createTensor(env, mk, mshape, OnnxJavaType.UINT8)
            } else if (feed == Feed.TWO) {
                val (ia, _) = chanArray(rgb, hole, c, false, false)
                val hv = if (c.holeOne) 1f else 0f
                val ma = FloatArray(n) { p -> if (hole[p].toInt() != 0) hv else 1f - hv }
                val ishape = if (nhwc) longArrayOf(1, h.toLong(), w.toLong(), 3) else longArrayOf(1, 3, h.toLong(), w.toLong())
                val mshape = if (nhwc) longArrayOf(1, h.toLong(), w.toLong(), 1) else longArrayOf(1, 1, h.toLong(), w.toLong())
                feeds[imgName] = floatTensor(ia, ishape)
                feeds[maskName] = floatTensor(ma, mshape)
            } else {
                val (a, cnt) = chanArray(rgb, hole, c, feed == Feed.CAT5, true)
                val shape = if (nhwc) longArrayOf(1, h.toLong(), w.toLong(), cnt.toLong()) else longArrayOf(1, cnt.toLong(), h.toLong(), w.toLong())
                feeds[imgName] = floatTensor(a, shape)
            }
            val result = s.run(feeds).use { res ->
                val t = res[outIdx] as OnnxTensor
                val out: FloatArray = when (t.info.type) {
                    OnnxJavaType.FLOAT -> {
                        val fb = t.floatBuffer
                        val o = FloatArray(fb.remaining())
                        fb.get(o)
                        o
                    }
                    OnnxJavaType.UINT8 -> {
                        val bb = t.byteBuffer
                        val o = FloatArray(bb.remaining())
                        for (i in o.indices) o[i] = (bb.get().toInt() and 0xFF).toFloat()
                        o
                    }
                    else -> throw IllegalStateException("Kiểu đầu ra ${t.info.type} chưa hỗ trợ")
                }
                if (out.size != 3 * n) throw IllegalStateException("Đầu ra ${out.size} != ${3 * n}")
                out
            }
            return result
        } finally {
            for (t in feeds.values) runCatching { t.close() }
        }
    }

    /** Đầu ra thô -> RGB phẳng 0..255. */
    private fun decode(o: FloatArray, outNorm: Int): ByteArray {
        val n = w * h
        val r = ByteArray(3 * n)
        for (p in 0 until n) for (ch in 0 until 3) {
            val v = if (outNhwc) o[p * 3 + ch] else o[ch * n + p]
            var x = when (outNorm) {
                0 -> v * 255f
                1 -> (v + 1f) * 127.5f
                else -> v
            }
            if (x.isNaN()) x = 0f
            r[ch * n + p] = x.roundToInt().coerceIn(0, 255).toByte()
        }
        return r
    }

    /** Dò quy ước chuẩn hoá vào/ra + chiều mask bằng ảnh thử: đúng quy ước thì vùng ngoài lỗ giữ nguyên. */
    private fun calibrate(): Cfg {
        val n = w * h
        val rgb = ByteArray(3 * n)
        val hole = ByteArray(n)
        for (p in 0 until n) {
            val x = p % w
            val y = p / w
            val tex = ((sin(x / 7.0) + sin(y / 5.0)) * 12).toInt()
            rgb[p] = (x * 255 / w + tex).coerceIn(0, 255).toByte()
            rgb[n + p] = (y * 255 / h + tex).coerceIn(0, 255).toByte()
            rgb[2 * n + p] = ((x + y) * 255 / (w + h) - tex).coerceIn(0, 255).toByte()
            if (x >= w * 3 / 8 && x < w * 5 / 8 && y >= h * 3 / 8 && y < h * 5 / 8) hole[p] = 1
        }
        var best: Cfg? = null
        var bestErr = Double.MAX_VALUE
        val norms = if (u8) listOf(2) else listOf(0, 1, 2)
        val outs = if (u8) listOf(2) else listOf(0, 1, 2)
        for (nm in norms) for (ho in listOf(true, false)) {
            val raw = runCatching { run(session, rgb, hole, Cfg(nm, ho, 0)) }.getOrNull() ?: continue
            for (on in outs) {
                val dec = decode(raw, on)
                var e = 0.0
                var cnt = 0
                for (p in 0 until n) if (hole[p].toInt() == 0) {
                    for (ch in 0 until 3) {
                        e += abs((dec[ch * n + p].toInt() and 0xFF) - (rgb[ch * n + p].toInt() and 0xFF))
                        cnt++
                    }
                }
                e /= cnt
                if (e < bestErr) { bestErr = e; best = Cfg(nm, ho, on) }
            }
        }
        if (best == null || bestErr > 30.0) {
            throw IllegalStateException("Không nhận ra quy ước vào/ra của ${spec.title} (sai số ${bestErr.toInt()})")
        }
        return best
    }

    // ------------------------------------------------------------------ API cho Inpainter
    /** Lấp vùng hole (255 = xoá) của crop (BGR 8UC3). Trả Mat BGR cùng cỡ crop. */
    fun fill(crop: Mat, holeM: Mat): Mat {
        val n = w * h
        val result = Mat()
        scoped {
            val sz = Size(w.toDouble(), h.toDouble())
            val down = crop.cols() > w || crop.rows() > h
            val small = mat()
            Imgproc.resize(crop, small, sz, 0.0, 0.0, if (down) Imgproc.INTER_AREA else Imgproc.INTER_CUBIC)
            val hs = mat()
            Imgproc.resize(holeM, hs, sz, 0.0, 0.0, if (down) Imgproc.INTER_AREA else Imgproc.INTER_LINEAR)
            Imgproc.threshold(hs, hs, 0.0, 255.0, Imgproc.THRESH_BINARY)

            val rgbM = mat()
            Imgproc.cvtColor(small, rgbM, Imgproc.COLOR_BGR2RGB)
            val chans = ArrayList<Mat>()
            Core.split(rgbM, chans)
            val tmp = ByteArray(n)
            val rgb = ByteArray(3 * n)
            for (c in 0 until 3) {
                chans[c].keep().get(0, 0, tmp)
                System.arraycopy(tmp, 0, rgb, c * n, n)
            }
            hs.get(0, 0, tmp)
            val hole = ByteArray(n)
            for (p in 0 until n) hole[p] = if (tmp[p].toInt() != 0) 1 else 0

            val out = decode(run(session, rgb, hole, cfg), cfg.outNorm)

            val planes = ArrayList<Mat>()
            for (c in 0 until 3) {
                val pl = Mat(h, w, CvType.CV_8UC1).keep()
                System.arraycopy(out, c * n, tmp, 0, n)
                pl.put(0, 0, tmp)
                planes.add(pl)
            }
            val merged = mat()
            Core.merge(planes, merged)
            val bgr = mat()
            Imgproc.cvtColor(merged, bgr, Imgproc.COLOR_RGB2BGR)
            Imgproc.resize(bgr, result, crop.size(), 0.0, 0.0, if (down) Imgproc.INTER_CUBIC else Imgproc.INTER_AREA)
        }
        return result
    }

    override fun close() {
        runCatching { session.close() }
    }

    companion object {
        private val THREADS = Runtime.getRuntime().availableProcessors().coerceIn(2, 6)
    }
}
EOF

# ============================================================ vá các file còn lại
python3 - <<'PY'
import re
P = "app/src/main/java/app/pixverseclean/"
buf = {}
def rd(p): return buf[p] if p in buf else open(p, encoding="utf-8").read()
def wr(p, s): buf[p] = s
def sub(p, old, new):
    s = rd(p)
    if old not in s:
        raise SystemExit("Không khớp trong %s:\n%s" % (p, old[:90]))
    wr(p, s.replace(old, new, 1))

# --- Jobs.kt: mỗi chế độ AI gắn với một model
sub(P + "Jobs.kt", 'enum class Mode(val label: String) {\n    MIGAN("MI-GAN · AI (GPU)"),',
    'enum class Mode(val label: String, val model: ModelSpec? = null) {\n'
    '    MIGAN("MI-GAN · AI (GPU)", Models.MIGAN),\n'
    '    DEEPFILL("DeepFill v2 · AI", Models.DEEPFILL),\n'
    '    LAMA("LaMa INT4/INT8 · AI (rất nặng)", Models.LAMA),')

# --- Inpainter.kt
p = P + "Inpainter.kt"
s = rd(p)
s = s.replace("ai: MiGan? = null", "ai: AiModel? = null")
s = s.replace("ai: MiGan): Boolean", "ai: AiModel): Boolean")
s = s.replace("if (mode == Mode.MIGAN && ai != null && !ai.broken) {", "if (mode.model != null && ai != null && !ai.broken) {")
s = s.replace('"MI-GAN lỗi: ', '"${mode.model?.title} lỗi: ')
s = s.replace("MiGan", "AiModel")
assert "Mode.MIGAN" not in s, "Inpainter còn tham chiếu cũ"
wr(p, s)

# --- VideoCleaner.kt
p = P + "VideoCleaner.kt"
s = rd(p)
s = s.replace("private var ai: MiGan? = null", "private var ai: AiModel? = null")
s = s.replace("mode == Mode.MIGAN -> ai?.takeIf", "mode.model != null -> ai?.takeIf")
a = s.index("        if (mode == Mode.MIGAN) {")
b = s.index("                null\n            }\n        }\n", a) + len("                null\n            }\n        }\n")
s = s[:a] + '''        mode.model?.let { spec ->
            ai = try {
                val f = ModelStore.ensure(ctx, spec, { Jobs.cancel }) { t, pct -> progress(t, pct) }
                progress("Lượt 2/2 · nạp ${spec.title}\\n(lần đầu đo tốc độ GPU/CPU, có thể mất vài chục giây)", 20)
                AiModel(ctx, spec, f)
            } catch (e: CancelledException) {
                throw e
            } catch (e: Throwable) {
                progress("Cảnh báo: ${spec.title} lỗi (${e.message?.take(120)}) → dùng Telea", 20)
                null
            }
        }
''' + s[b:]
s = s.replace("MiGan", "AiModel")
assert "Mode.MIGAN" not in s, "VideoCleaner còn tham chiếu cũ"
wr(p, s)

# --- MainActivity.kt: bấm chế độ AI -> tự tải model; nhãn hiện trạng thái tải
p = P + "MainActivity.kt"
sub(p, "val b = pill(m.label) { mode = m; refreshModes() }", "val b = pill(m.label) { mode = m; refreshModes(); prefetch(m) }")
sub(p, "            val on = m == mode\n", "            val on = m == mode\n"
    "            b.text = m.label + (m.model?.let { if (ModelStore.has(this, it)) \"  ✓ đã tải\" else \"  ⬇ ${it.sizeMb} MB\" } ?: \"\")\n")
sub(p, "    private fun pill(text: String,", '''    private fun prefetch(m: Mode) {
        val spec = m.model ?: return
        if (ModelStore.has(this, spec)) return
        status.text = "Đang chuẩn bị tải ${spec.title}…"
        Thread {
            try {
                ModelStore.ensure(applicationContext, spec, { false }) { t, pct ->
                    runOnUiThread { status.text = t; bar.progress = pct }
                }
                runOnUiThread { status.text = "Đã tải ${spec.title}"; bar.progress = 0; refreshModes() }
            } catch (e: Throwable) {
                runOnUiThread { status.text = "Lỗi tải ${spec.title}: ${e.message}"; bar.progress = 0 }
            }
        }.start()
    }

    private fun pill(text: String,''')

# --- Manifest: quyền mạng
p = "app/src/main/AndroidManifest.xml"
s = rd(p)
if "android.permission.INTERNET" not in s:
    s = s.replace('    <uses-permission android:name="android.permission.POST_NOTIFICATIONS" />',
                  '    <uses-permission android:name="android.permission.INTERNET" />\n    <uses-permission android:name="android.permission.POST_NOTIFICATIONS" />', 1)
    wr(p, s)

# --- build.gradle.kts: ORT mới (opset 21 / INT4 cho LaMa), bỏ noCompress model nhúng
p = "app/build.gradle.kts"
s = rd(p)
s = re.sub(r"onnxruntime-android:[0-9.]+", "onnxruntime-android:1.27.0", s)
s = s.replace('    // model ONNX nằm trong assets: không nén để nạp nhanh\n    androidResources { noCompress += "onnx" }\n', "")
wr(p, s)

# --- README
p = "README.md"
s = rd(p)
s = s.replace("model `app/src/main/assets/migan_pipeline_v2.onnx` (ONNX Runtime).",
              "model tải từ Hugging Face khi bấm chế độ (MI-GAN, DeepFill v2, LaMa INT4/INT8), lưu trong bộ nhớ app, chạy bằng ONNX Runtime.")
wr(p, s)
for fp, txt in buf.items():
    open(fp, "w", encoding="utf-8").write(txt)
print("vá xong")
PY

rm -f $P/MiGan.kt
rm -f app/src/main/assets/*.onnx
rmdir app/src/main/assets 2>/dev/null || true

git add -A && git commit -m "Model AI tải từ Hugging Face khi chọn (MI-GAN, DeepFill v2, LaMa), bỏ onnx khỏi project" && git push
