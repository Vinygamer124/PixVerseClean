package app.pixverseclean

import android.net.Uri
import android.os.Handler
import android.os.Looper
import java.util.concurrent.ConcurrentLinkedQueue

enum class Mode(val label: String, val model: ModelSpec? = null) {
    MIGAN("MI-GAN · AI (GPU)", Models.MIGAN),
    DEEPFILL("DeepFill v2 · AI", Models.DEEPFILL),
    LAMA("LaMa INT4/INT8 · AI (rất nặng)", Models.LAMA),
    FAST("Nhanh · Telea"),
    CLONE("Clone · giữ chi tiết"),
    MASK("Chỉ xuất mặt nạ")
}

/** maskUri != null: dùng thẳng video mask này (trắng = vùng xoá), bỏ qua bộ dò watermark. */
data class Job(val uri: Uri, val mode: Mode, val maskUri: Uri? = null)

/** Trạng thái dùng chung giữa Activity và Service. */
object Jobs {
    val queue = ConcurrentLinkedQueue<Job>()

    @Volatile var cancel = false
    @Volatile var running = false
    @Volatile var listener: ((String, Int) -> Unit)? = null

    private val main = Handler(Looper.getMainLooper())

    fun emit(text: String, percent: Int) {
        main.post { listener?.invoke(text, percent) }
    }
}

class CancelledException : Exception("Đã huỷ")
