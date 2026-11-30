package app.pixverseclean

import org.opencv.core.Mat

/** Gom các Mat tạm để giải phóng bộ nhớ native một lượt. */
class MatScope {
    private val items = ArrayList<Mat>()

    fun <T : Mat> T.keep(): T {
        items.add(this)
        return this
    }

    fun mat(): Mat = Mat().keep()

    fun close() {
        items.forEach { it.release() }
        items.clear()
    }
}

inline fun <R> scoped(block: MatScope.() -> R): R {
    val s = MatScope()
    try {
        return s.block()
    } finally {
        s.close()
    }
}

fun oddSize(v: Double): Double {
    val i = Math.round(v).toInt()
    return (if (i % 2 == 0) i + 1 else i).toDouble()
}
