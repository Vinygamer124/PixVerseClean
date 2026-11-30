package app.pixverseclean

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.providers.NNAPIFlags
import android.content.Context
import android.os.SystemClock
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.EnumSet

/**
 * MI-GAN (Picsart) inpainting bằng ONNX Runtime.
 *
 * Model `migan_pipeline_v2.onnx`: image uint8 [1,3,H,W] (RGB), mask uint8 [1,1,H,W]
 * (255 = giữ nguyên, 0 = vùng cần lấp — NGƯỢC với mặt nạ của app), kết quả uint8 [1,3,H,W].
 * Ở đây cố định 512×512 để NNAPI (GPU/NPU) chạy được shape tĩnh.
 *
 * Backend: lần đầu thử NNAPI (GPU/NPU của máy) và XNNPACK (CPU), đo tốc độ rồi chọn cái nhanh hơn.
 * Kết quả chọn được nhớ cho các video sau trong cùng phiên.
 */
class MiGan(ctx: Context) : AutoCloseable {

    enum class Backend(val label: String) {
        NNAPI("GPU/NPU · NNAPI"),
        XNNPACK("CPU · XNNPACK"),
        CPU("CPU")
    }

    /** true khi lỗi lúc chạy -> Inpainter chuyển sang Telea cho các frame sau. */
    @Volatile var broken = false

    var backend: Backend = Backend.CPU
        private set

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private lateinit var session: OrtSession

    init {
        val bytes = ctx.assets.open(MODEL).use { it.readBytes() }
        val cached = chosen
        if (cached != null) {
            session = create(bytes, cached)
            backend = cached
        } else {
            var bestB: Backend? = null
            var bestS: OrtSession? = null
            var bestMs = Long.MAX_VALUE
            for (b in listOf(Backend.NNAPI, Backend.XNNPACK)) {
                val s = runCatching { create(bytes, b) }.getOrNull() ?: continue
                val ms = runCatching { bench(s) }.getOrNull()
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
            session = bestS
            backend = bestB!!
            chosen = backend
        }
    }

    private fun create(bytes: ByteArray, b: Backend): OrtSession {
        val o = OrtSession.SessionOptions()
        o.addFreeDimensionOverrideByName("batch_size", 1)
        o.addFreeDimensionOverrideByName("height", N.toLong())
        o.addFreeDimensionOverrideByName("width", N.toLong())
        o.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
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

    /** Chạy 2 lần (lần 1 = biên dịch/khởi động), trả về thời gian lần 2 (ms). */
    private fun bench(s: OrtSession): Long {
        val plane = N * N
        val img = ByteBuffer.allocateDirect(3 * plane).order(ByteOrder.nativeOrder())
        val mk = ByteBuffer.allocateDirect(plane).order(ByteOrder.nativeOrder())
        for (i in 0 until plane) mk.put(i, 255.toByte())
        var t = 0L
        repeat(2) {
            img.rewind(); mk.rewind()
            val t0 = SystemClock.elapsedRealtime()
            infer(s, img, mk)
            t = SystemClock.elapsedRealtime() - t0
        }
        return t
    }

    private fun infer(s: OrtSession, img: ByteBuffer, mk: ByteBuffer): ByteArray {
        val ti = OnnxTensor.createTensor(env, img, longArrayOf(1, 3, N.toLong(), N.toLong()), OnnxJavaType.UINT8)
        val tm = OnnxTensor.createTensor(env, mk, longArrayOf(1, 1, N.toLong(), N.toLong()), OnnxJavaType.UINT8)
        try {
            s.run(mapOf("image" to ti, "mask" to tm)).use { res ->
                val ob = (res[0] as OnnxTensor).byteBuffer
                ob.rewind()
                val out = ByteArray(3 * N * N)
                ob.get(out)
                return out
            }
        } finally {
            ti.close()
            tm.close()
        }
    }

    /**
     * Lấp vùng hole (255 = xoá) của `crop` (BGR 8UC3). Trả về Mat BGR cùng kích thước crop
     * (vùng ngoài hole có thể hơi mờ do resize — Inpainter chỉ trộn phần trong mặt nạ mềm).
     */
    fun fill(crop: Mat, hole: Mat): Mat {
        val plane = N * N
        val sz = Size(N.toDouble(), N.toDouble())
        val down = crop.cols() > N || crop.rows() > N
        val result = Mat()
        scoped {
            val small = mat()
            Imgproc.resize(crop, small, sz, 0.0, 0.0, if (down) Imgproc.INTER_AREA else Imgproc.INTER_CUBIC)
            val hs = mat()
            Imgproc.resize(hole, hs, sz, 0.0, 0.0, if (down) Imgproc.INTER_AREA else Imgproc.INTER_LINEAR)
            Imgproc.threshold(hs, hs, 0.0, 255.0, Imgproc.THRESH_BINARY)   // >0 = hole (bảo thủ)
            small.setTo(org.opencv.core.Scalar(0.0, 0.0, 0.0), hs)          // không để watermark lọt vào model

            val rgb = mat()
            Imgproc.cvtColor(small, rgb, Imgproc.COLOR_BGR2RGB)
            val chans = ArrayList<Mat>()
            Core.split(rgb, chans)
            val tmp = ByteArray(plane)
            val img = ByteBuffer.allocateDirect(3 * plane).order(ByteOrder.nativeOrder())
            for (c in 0 until 3) {
                chans[c].keep().get(0, 0, tmp)
                img.put(tmp)
            }
            img.rewind()

            val known = mat()
            Core.bitwise_not(hs, known)                                     // 255 = giữ, 0 = lấp
            known.get(0, 0, tmp)
            val mk = ByteBuffer.allocateDirect(plane).order(ByteOrder.nativeOrder())
            mk.put(tmp)
            mk.rewind()

            val out = infer(session, img, mk)

            val planes = ArrayList<Mat>()
            for (c in 0 until 3) {
                val p = Mat(N, N, CvType.CV_8UC1).keep()
                System.arraycopy(out, c * plane, tmp, 0, plane)
                p.put(0, 0, tmp)
                planes.add(p)
            }
            val merged = mat()
            Core.merge(planes, merged)
            val bgr = mat()
            Imgproc.cvtColor(merged, bgr, Imgproc.COLOR_RGB2BGR)
            Imgproc.resize(
                bgr, result, crop.size(), 0.0, 0.0,
                if (down) Imgproc.INTER_CUBIC else Imgproc.INTER_AREA
            )
        }
        return result
    }

    override fun close() {
        runCatching { session.close() }
    }

    companion object {
        private const val MODEL = "migan_pipeline_v2.onnx"
        const val N = 512
        private val THREADS = Runtime.getRuntime().availableProcessors().coerceIn(2, 6)

        @Volatile private var chosen: Backend? = null
    }
}
