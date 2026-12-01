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
    val AOTGAN = ModelSpec(
        "aotgan", "AOT-GAN", "aotgan.onnx",
        HF + "qualcomm/AOT-GAN/resolve/d845c4d21f7f189a253fc45366a43780fb7a21e6/AOT-GAN.onnx", 61,
        sha256 = "7bbd8b521bbcb225027870c75be14396f1481ba29b6e4638d4e8715e0e06812f"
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
