package app.pixverseclean

import android.content.ContentValues
import android.content.Context
import android.media.Image
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMuxer
import android.net.Uri
import android.os.SystemClock
import android.provider.MediaStore
import android.provider.OpenableColumns
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.Size
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import java.nio.ByteBuffer
import java.util.Locale

/**
 * Pipeline: giải mã (MediaCodec, buffer YUV) -> tìm mặt nạ (lượt 1) -> inpainting (lượt 2)
 * -> mã hoá H.264 -> MediaMuxer (MP4). Âm thanh được copy nguyên.
 * Lượt 1 lưu mặt nạ mọi khung để lượt 2 gộp mặt nạ ±1 khung (chống chớp khi watermark chuyển động).
 */
class VideoCleaner(
    private val ctx: Context,
    private val uri: Uri,
    private val mode: Mode,
    private val maskUri: Uri? = null,
    private val progress: (String, Int) -> Unit
) {
    private class Info(
        val vTrack: Int, val aTrack: Int, val mime: String,
        val w: Int, val h: Int, val rotation: Int, val fps: Int,
        val bitrate: Int, val durationUs: Long
    )

    private var totalFrames = 0
    private var gl: GlClone? = null
    private var ai: AiModel? = null
    private var pass2Start = 0L
    private var lastEmit = 0L

    fun run(): Uri {
        val info = probe()
        totalFrames = if (info.durationUs > 0) (info.durationUs * info.fps / 1_000_000L).toInt() else 0
        progress("Lượt 1/2 · dò mặt nạ watermark\nđang bắt đầu…", 0)
        val external = maskUri != null
        val masks = if (external) loadExternalMasks(info) else scanMasks(info)
        if (!external) totalFrames = masks.size
        progress("Lượt 2/2 · xoá watermark (${mode.label})\nđang khởi tạo…", 20)
        return encodePass(info, masks)
    }

    private fun fmtDur(sec: Double): String {
        val s = sec.toLong()
        return when {
            s >= 3600 -> "${s / 3600} giờ ${(s % 3600) / 60} phút"
            s >= 60 -> "${s / 60} phút ${s % 60} giây"
            else -> "$s giây"
        }
    }

    /** Báo tiến trình lượt 2: frame đang xử lý, tốc độ, thời gian còn lại, bước con (GPU). */
    private fun report2(i: Int, extra: String, force: Boolean = false) {
        val now = SystemClock.elapsedRealtime()
        if (!force && now - lastEmit < 250) return
        lastEmit = now
        val n = maxOf(totalFrames, i + 1)
        val el = (now - pass2Start) / 1000.0
        val per = if (i > 0) el / i else 0.0
        val eta = if (i > 0) fmtDur(per * (n - i)) else "…"
        val pct = 20 + (i * 78L / n).toInt().coerceIn(0, 78)
        val fb = when {
            mode == Mode.CLONE && gl?.broken != false -> " · Telea dự phòng"
            mode.model != null -> ai?.takeIf { !it.broken }?.let { " · " + it.backend.label } ?: " · Telea dự phòng"
            else -> ""
        }
        val l1 = "Lượt 2/2 · ${mode.label}$fb" + if (maskUri != null) " · mask ngoài" else ""
        val l2 = "Frame ${i + 1}/$n · " + String.format(Locale.US, "%.2f", per) + " s/frame · còn ~$eta"
        progress(if (extra.isEmpty()) "$l1\n$l2" else "$l1\n$l2\n$extra", pct)
    }

    // ------------------------------------------------------------------ probe
    private fun probe(u: Uri = uri): Info {
        val ex = MediaExtractor()
        try {
            ex.setDataSource(ctx, u, null)
            var v = -1
            var a = -1
            for (i in 0 until ex.trackCount) {
                val m = ex.getTrackFormat(i).getString(MediaFormat.KEY_MIME) ?: continue
                if (m.startsWith("video/") && v < 0) v = i
                else if (m.startsWith("audio/") && a < 0) a = i
            }
            require(v >= 0) { "Không tìm thấy track video" }
            val f = ex.getTrackFormat(v)
            val w = f.getInteger(MediaFormat.KEY_WIDTH)
            val h = f.getInteger(MediaFormat.KEY_HEIGHT)
            require(w % 2 == 0 && h % 2 == 0) { "Chiều rộng/cao phải là số chẵn ($w×$h)" }
            val rot = if (f.containsKey(MediaFormat.KEY_ROTATION)) f.getInteger(MediaFormat.KEY_ROTATION) else 0
            val fps = runCatching { f.getInteger(MediaFormat.KEY_FRAME_RATE) }.getOrNull()
                ?: runCatching { f.getFloat(MediaFormat.KEY_FRAME_RATE).toInt() }.getOrNull() ?: 24
            val br = runCatching { f.getInteger(MediaFormat.KEY_BIT_RATE) }.getOrNull() ?: (w * h * 5)
            val dur = runCatching { f.getLong(MediaFormat.KEY_DURATION) }.getOrNull() ?: 0L
            return Info(v, a, f.getString(MediaFormat.KEY_MIME)!!, w, h, rot, fps.coerceIn(1, 120), br, dur)
        } finally {
            ex.release()
        }
    }

    // ------------------------------------------------------------------ decode loop
    private fun decodeLoop(info: Info, src: Uri = uri, onFrame: (Mat, Long, Int) -> Unit) {
        val ex = MediaExtractor()
        ex.setDataSource(ctx, src, null)
        ex.selectTrack(info.vTrack)
        val fmt = ex.getTrackFormat(info.vTrack)
        fmt.setInteger(
            MediaFormat.KEY_COLOR_FORMAT,
            MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible
        )
        val dec = MediaCodec.createDecoderByType(info.mime)
        dec.configure(fmt, null, null, 0)
        dec.start()
        val bi = MediaCodec.BufferInfo()
        var inDone = false
        var outDone = false
        var idx = 0
        try {
            while (!outDone) {
                if (Jobs.cancel) throw CancelledException()
                if (!inDone) {
                    val i = dec.dequeueInputBuffer(5000)
                    if (i >= 0) {
                        val buf = dec.getInputBuffer(i)!!
                        val n = ex.readSampleData(buf, 0)
                        if (n < 0) {
                            dec.queueInputBuffer(i, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inDone = true
                        } else {
                            dec.queueInputBuffer(i, 0, n, ex.sampleTime, 0)
                            ex.advance()
                        }
                    }
                }
                val o = dec.dequeueOutputBuffer(bi, 5000)
                if (o >= 0) {
                    if (bi.size > 0) {
                        val img = dec.getOutputImage(o)
                        if (img != null) {
                            var bgr = imageToBgr(img, info.w, info.h)
                            img.close()
                            bgr = upright(bgr, info.rotation)
                            try {
                                onFrame(bgr, bi.presentationTimeUs, idx)
                            } finally {
                                bgr.release()
                            }
                            idx++
                        }
                    }
                    dec.releaseOutputBuffer(o, false)
                    if (bi.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) outDone = true
                }
            }
        } finally {
            runCatching { dec.stop() }
            dec.release()
            ex.release()
        }
    }

    // ------------------------------------------------------------------ pass 1
    /**
     * Mask ngoài: đọc video mask, frame i của mask = mặt nạ của frame i của video gốc. Trắng (>127) = vùng xoá.
     * Dùng y nguyên: không dò, không gộp ±1 khung, không nở/co, không đo độ giống.
     * Nếu mask khác kích thước thì phóng/thu (nearest) cho vừa khung video gốc.
     */
    private fun loadExternalMasks(info: Info): List<ByteArray> {
        val mu = maskUri!!
        val mi = probe(mu)
        val swap = info.rotation == 90 || info.rotation == 270
        val uw = if (swap) info.h else info.w
        val uh = if (swap) info.w else info.h
        val list = ArrayList<ByteArray>()
        decodeLoop(mi, mu) { frame, _, _ ->
            val g = Mat()
            Imgproc.cvtColor(frame, g, Imgproc.COLOR_BGR2GRAY)
            val m = Mat()
            Imgproc.threshold(g, m, 127.0, 255.0, Imgproc.THRESH_BINARY)
            g.release()
            val out = if (m.cols() != uw || m.rows() != uh) {
                val r = Mat()
                Imgproc.resize(m, r, Size(uw.toDouble(), uh.toDouble()), 0.0, 0.0, Imgproc.INTER_NEAREST)
                m.release()
                r
            } else m
            val buf = MatOfByte()
            Imgcodecs.imencode(".png", out, buf)
            list.add(buf.toArray())
            out.release()
            buf.release()
            if (list.size % 6 == 0) {
                val tot = if (totalFrames > 0) "~$totalFrames" else "?"
                val pct = if (mi.durationUs > 0) (list.size * 1_000_000L * 20 / (mi.durationUs * mi.fps)).toInt().coerceIn(0, 20) else 0
                progress("Lượt 1/2 · đọc video mask\nFrame ${list.size}/$tot", pct)
            }
        }
        require(list.isNotEmpty()) { "Video mask không có frame nào" }
        return list
    }

    /** Mặt nạ cả khung cho frame i (mask ngắn hơn video thì dùng lại frame mask cuối). */
    private fun externalFull(masks: List<ByteArray>, i: Int, frame: Mat): Mat {
        val mk = loadMask(masks[minOf(i, masks.size - 1)])
        if (mk.rows() == frame.rows() && mk.cols() == frame.cols()) return mk
        val r = Mat()
        Imgproc.resize(mk, r, frame.size(), 0.0, 0.0, Imgproc.INTER_NEAREST)
        mk.release()
        return r
    }

    private fun scanMasks(info: Info): List<ByteArray> {
        val list = ArrayList<ByteArray>()
        decodeLoop(info) { frame, pts, _ ->
            val m = WatermarkDetector.detectBand(frame)
            val buf = MatOfByte()
            Imgcodecs.imencode(".png", m, buf)
            list.add(buf.toArray())
            m.release()
            buf.release()
            if (list.size % 6 == 0) {
                val tot = if (totalFrames > 0) "~$totalFrames" else "?"
                val pct = if (info.durationUs > 0) (pts * 20 / info.durationUs).toInt().coerceIn(0, 20) else 0
                progress("Lượt 1/2 · dò mặt nạ watermark\nFrame ${list.size}/$tot", pct)
            }
        }
        return list
    }

    private fun loadMask(bytes: ByteArray): Mat {
        val mb = MatOfByte()
        mb.fromArray(*bytes)
        val m = Imgcodecs.imdecode(mb, Imgcodecs.IMREAD_GRAYSCALE)
        mb.release()
        return m
    }

    // ------------------------------------------------------------------ pass 2
    private class Sink(val muxer: MediaMuxer, val audioFmt: MediaFormat?) {
        var vOut = -1
        var aOut = -1
        var started = false
        var eos = false

        fun drain(enc: MediaCodec, timeoutUs: Long) {
            val bi = MediaCodec.BufferInfo()
            while (true) {
                val o = enc.dequeueOutputBuffer(bi, timeoutUs)
                if (o == MediaCodec.INFO_TRY_AGAIN_LATER) return
                if (o == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    vOut = muxer.addTrack(enc.outputFormat)
                    aOut = audioFmt?.let { af -> runCatching { muxer.addTrack(af) }.getOrDefault(-1) } ?: -1
                    muxer.start()
                    started = true
                } else if (o >= 0) {
                    val buf = enc.getOutputBuffer(o)!!
                    if (bi.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0) bi.size = 0
                    if (bi.size > 0 && started) {
                        buf.position(bi.offset)
                        buf.limit(bi.offset + bi.size)
                        muxer.writeSampleData(vOut, buf, bi)
                    }
                    enc.releaseOutputBuffer(o, false)
                    if (bi.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) {
                        eos = true
                        return
                    }
                }
            }
        }
    }

    private fun encodePass(info: Info, masks: List<ByteArray>): Uri {
        val name = (displayName() ?: "video").substringBeforeLast('.') +
            (if (mode == Mode.MASK) "_mask" else "_clean") + ".mp4"
        val values = ContentValues().apply {
            put(MediaStore.Video.Media.DISPLAY_NAME, name)
            put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
            put(MediaStore.Video.Media.RELATIVE_PATH, "Movies/PixVerseClean")
            put(MediaStore.Video.Media.IS_PENDING, 1)
        }
        val outUri = ctx.contentResolver.insert(
            MediaStore.Video.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY), values
        ) ?: error("Không tạo được tệp đầu ra")
        val pfd = ctx.contentResolver.openFileDescriptor(outUri, "rw") ?: error("Không mở được tệp đầu ra")

        var audioFmt: MediaFormat? = null
        if (info.aTrack >= 0) {
            val ax = MediaExtractor()
            ax.setDataSource(ctx, uri, null)
            audioFmt = ax.getTrackFormat(info.aTrack)
            ax.release()
        }

        val muxer = MediaMuxer(pfd.fileDescriptor, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
        muxer.setOrientationHint(info.rotation)
        val sink = Sink(muxer, audioFmt)

        val ef = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, info.w, info.h).apply {
            setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
            setInteger(MediaFormat.KEY_BIT_RATE, info.bitrate)
            setInteger(MediaFormat.KEY_FRAME_RATE, info.fps)
            setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
        }
        val enc = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
        enc.configure(ef, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
        enc.start()

        if (mode == Mode.CLONE) {
            gl = try {
                GlClone()
            } catch (e: Throwable) {
                progress("Cảnh báo: OpenGL lỗi (${e.message?.take(120)}) → dùng Telea thay cho Clone", 20)
                null
            }
        }

        mode.model?.let { spec ->
            ai = try {
                val f = ModelStore.ensure(ctx, spec, { Jobs.cancel }) { t, pct -> progress(t, pct) }
                progress("Lượt 2/2 · nạp ${spec.title}\n(lần đầu đo tốc độ GPU/CPU, có thể mất vài chục giây)", 20)
                AiModel(ctx, spec, f)
            } catch (e: CancelledException) {
                throw e
            } catch (e: Throwable) {
                progress("Cảnh báo: ${spec.title} lỗi (${e.message?.take(120)}) → dùng Telea", 20)
                null
            }
        }

        val swap = info.rotation == 90 || info.rotation == 270
        val uw = if (swap) info.h else info.w
        val uh = if (swap) info.w else info.h
        val band = WatermarkDetector.band(uw, uh)
        var lastPts = 0L
        var ok = false

        try {
            decodeLoop(info) { frame, pts, i ->
                if (i == 0) pass2Start = SystemClock.elapsedRealtime()
                report2(i, "đang xử lý frame này…", force = true)
                val full: Mat
                if (maskUri != null) {
                    full = externalFull(masks, i, frame)
                } else {
                    full = Mat.zeros(frame.size(), CvType.CV_8UC1)
                    val acc = Mat.zeros(band.height, band.width, CvType.CV_8UC1)
                    for (k in maxOf(0, i - 1)..minOf(masks.size - 1, i + 1)) {
                        val mk = loadMask(masks[k])
                        if (mk.rows() == acc.rows() && mk.cols() == acc.cols()) Core.bitwise_or(acc, mk, acc)
                        mk.release()
                    }
                    acc.copyTo(Mat(full, band))
                    acc.release()
                }

                var outFrame = frame
                if (mode == Mode.MASK) {
                    outFrame = Mat()
                    Imgproc.cvtColor(full, outFrame, Imgproc.COLOR_GRAY2BGR)
                } else {
                    Inpainter.clean(frame, full, mode, gl, ai) { step -> report2(i, step) }
                }
                full.release()

                val stored = backToStorage(outFrame, info.rotation)
                feed(enc, sink, stored, pts, info.w, info.h)
                stored.release()
                if (outFrame !== frame) outFrame.release()

                lastPts = pts
            }

            // kết thúc video
            while (true) {
                val i = enc.dequeueInputBuffer(10000)
                if (i >= 0) {
                    enc.queueInputBuffer(i, 0, 0, lastPts, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                    break
                }
                sink.drain(enc, 0)
            }
            while (!sink.eos) sink.drain(enc, 10000)

            // copy âm thanh
            if (info.aTrack >= 0 && sink.aOut >= 0) copyAudio(info, sink)
            muxer.stop()
            ok = true
        } finally {
            runCatching { gl?.close() }
            gl = null
            runCatching { ai?.close() }
            ai = null
            runCatching { enc.stop() }
            enc.release()
            runCatching { muxer.release() }
            runCatching { pfd.close() }
            if (ok) {
                val done = ContentValues().apply { put(MediaStore.Video.Media.IS_PENDING, 0) }
                ctx.contentResolver.update(outUri, done, null, null)
            } else {
                runCatching { ctx.contentResolver.delete(outUri, null, null) }
            }
        }
        progress("Xong · Movies/PixVerseClean/$name", 100)
        return outUri
    }

    private fun feed(enc: MediaCodec, sink: Sink, bgr: Mat, pts: Long, w: Int, h: Int) {
        while (true) {
            sink.drain(enc, 0)
            val i = enc.dequeueInputBuffer(10000)
            if (i >= 0) {
                val img = enc.getInputImage(i)!!
                writeBgrToImage(bgr, img, w, h)
                enc.queueInputBuffer(i, 0, w * h * 3 / 2, pts, 0)
                return
            }
        }
    }

    private fun copyAudio(info: Info, sink: Sink) {
        val ax = MediaExtractor()
        ax.setDataSource(ctx, uri, null)
        ax.selectTrack(info.aTrack)
        val buf = ByteBuffer.allocate(1 shl 20)
        val abi = MediaCodec.BufferInfo()
        while (true) {
            val n = ax.readSampleData(buf, 0)
            if (n < 0) break
            val flags = if (ax.sampleFlags and MediaExtractor.SAMPLE_FLAG_SYNC != 0) MediaCodec.BUFFER_FLAG_KEY_FRAME else 0
            abi.set(0, n, ax.sampleTime, flags)
            sink.muxer.writeSampleData(sink.aOut, buf, abi)
            ax.advance()
        }
        ax.release()
    }

    private fun displayName(): String? =
        ctx.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getString(0) else null
        }

    // ------------------------------------------------------------------ Image <-> Mat
    private fun imageToBgr(img: Image, w: Int, h: Int): Mat {
        val yuv = ByteArray(w * h * 3 / 2)
        val p = img.planes
        readPlane(p[0], w, h, yuv, 0)
        readPlane(p[1], w / 2, h / 2, yuv, w * h)
        readPlane(p[2], w / 2, h / 2, yuv, w * h * 5 / 4)
        val m = Mat(h * 3 / 2, w, CvType.CV_8UC1)
        m.put(0, 0, yuv)
        val bgr = Mat()
        Imgproc.cvtColor(m, bgr, Imgproc.COLOR_YUV2BGR_I420)
        m.release()
        return bgr
    }

    private fun readPlane(p: Image.Plane, w: Int, h: Int, dst: ByteArray, off: Int) {
        val buf = p.buffer.duplicate()
        val rs = p.rowStride
        val ps = p.pixelStride
        val row = ByteArray(rs)
        for (r in 0 until h) {
            val pos = r * rs
            val len = minOf((w - 1) * ps + 1, buf.limit() - pos)
            buf.position(pos)
            if (ps == 1) {
                buf.get(dst, off + r * w, minOf(w, len))
            } else {
                buf.get(row, 0, len)
                for (c in 0 until w) {
                    val k = c * ps
                    if (k < len) dst[off + r * w + c] = row[k]
                }
            }
        }
    }

    private fun writeBgrToImage(bgr: Mat, img: Image, w: Int, h: Int) {
        val i420 = Mat()
        Imgproc.cvtColor(bgr, i420, Imgproc.COLOR_BGR2YUV_I420)
        val data = ByteArray(w * h * 3 / 2)
        i420.get(0, 0, data)
        i420.release()
        val p = img.planes
        writePlane(p[0], data, 0, w, h)
        writePlane(p[1], data, w * h, w / 2, h / 2)
        writePlane(p[2], data, w * h * 5 / 4, w / 2, h / 2)
    }

    private fun writePlane(p: Image.Plane, src: ByteArray, off: Int, w: Int, h: Int) {
        val buf = p.buffer
        val rs = p.rowStride
        val ps = p.pixelStride
        if (ps == 1) {
            for (r in 0 until h) {
                buf.position(r * rs)
                buf.put(src, off + r * w, w)
            }
        } else {
            for (r in 0 until h) for (c in 0 until w) buf.put(r * rs + c * ps, src[off + r * w + c])
        }
    }

    // ------------------------------------------------------------------ xoay
    private fun upright(m: Mat, rot: Int): Mat {
        val code = when (rot) {
            90 -> Core.ROTATE_90_CLOCKWISE
            180 -> Core.ROTATE_180
            270 -> Core.ROTATE_90_COUNTERCLOCKWISE
            else -> return m
        }
        val o = Mat()
        Core.rotate(m, o, code)
        m.release()
        return o
    }

    private fun backToStorage(m: Mat, rot: Int): Mat {
        val code = when (rot) {
            90 -> Core.ROTATE_90_COUNTERCLOCKWISE
            180 -> Core.ROTATE_180
            270 -> Core.ROTATE_90_CLOCKWISE
            else -> return m.clone()
        }
        val o = Mat()
        Core.rotate(m, o, code)
        return o
    }
}
