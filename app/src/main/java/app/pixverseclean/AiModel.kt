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
