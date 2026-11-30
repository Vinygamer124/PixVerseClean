package app.pixverseclean

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/**
 * Tìm mặt nạ watermark "PixVerse.ai" (chữ, logo, khung chuyển lật/trượt có viền mờ)
 * trong dải góc trên bên phải của khung hình. Không dùng AI.
 *
 * Ý tưởng: watermark là vật thể trắng xám, ít bão hoà, sáng hơn nền cục bộ.
 *  1. Nền cục bộ = median cửa sổ lớn trên ảnh thu nhỏ (to hơn logo nên logo không bị coi là nền).
 *  2. "Lõi" = rất sáng hơn nền; "viền mờ" = sáng hơn nền chút ít nhưng nằm sát lõi.
 *  3. Chỉ giữ viền mờ nào dính với lõi (geodesic reconstruction), lấp lỗ, nở ra vài pixel.
 */
object WatermarkDetector {
    private const val BAND_X = 0.52
    private const val BAND_H = 0.14

    /** Dải tìm kiếm (toạ độ ảnh đã xoay thẳng đứng). */
    fun band(w: Int, h: Int): Rect {
        val x = (w * BAND_X).toInt()
        return Rect(x, 0, w - x, (h * BAND_H).toInt())
    }

    /** Trả về mặt nạ 0/255 cùng kích thước với dải. Người gọi phải release(). */
    fun detectBand(bgr: Mat): Mat {
        val out = Mat()
        scoped {
            val s = maxOf(1.0, bgr.cols() / 768.0)
            val roi = Mat(bgr, band(bgr.cols(), bgr.rows()))

            val g = mat()
            Imgproc.cvtColor(roi, g, Imgproc.COLOR_BGR2GRAY)
            val hsv = mat()
            Imgproc.cvtColor(roi, hsv, Imgproc.COLOR_BGR2HSV)
            val chans = ArrayList<Mat>()
            Core.split(hsv, chans)
            chans.forEach { it.keep() }
            val sat = chans[1]

            // nền cục bộ
            val gs = mat()
            Imgproc.resize(g, gs, Size(), 0.25 / s, 0.25 / s, Imgproc.INTER_AREA)
            val bgSmall = mat()
            Imgproc.medianBlur(gs, bgSmall, 31)
            val bg = mat()
            Imgproc.resize(bgSmall, bg, g.size(), 0.0, 0.0, Imgproc.INTER_LINEAR)

            val g16 = mat(); g.convertTo(g16, CvType.CV_16S)
            val bg16 = mat(); bg.convertTo(bg16, CvType.CV_16S)
            val d = mat(); Core.subtract(g16, bg16, d)

            val satLow = mat()
            Imgproc.threshold(sat, satLow, 79.0, 255.0, Imgproc.THRESH_BINARY_INV)
            val bright = mat()
            Imgproc.threshold(g, bright, 70.0, 255.0, Imgproc.THRESH_BINARY)

            // lõi
            val strong = mat()
            Core.compare(d, Scalar(26.0), strong, Core.CMP_GT)
            Core.bitwise_and(strong, satLow, strong)
            Core.bitwise_and(strong, bright, strong)

            // viền mờ trong bán kính ~14px quanh lõi
            val k29 = Imgproc.getStructuringElement(
                Imgproc.MORPH_ELLIPSE, Size(oddSize(29 * s), oddSize(29 * s))
            ).keep()
            val reach = mat()
            Imgproc.dilate(strong, reach, k29)
            val weak = mat()
            Core.compare(d, Scalar(8.0), weak, Core.CMP_GT)
            Core.bitwise_and(weak, satLow, weak)
            Core.bitwise_and(weak, reach, weak)
            val k3 = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(3.0, 3.0)).keep()
            Imgproc.morphologyEx(weak, weak, Imgproc.MORPH_CLOSE, k3)
            Core.bitwise_or(weak, strong, weak)

            // chỉ giữ phần viền mờ dính với lõi
            var rec = strong.clone()
            repeat((16 * s).toInt()) {
                val t = Mat()
                Imgproc.dilate(rec, t, k3)
                Core.bitwise_and(t, weak, t)
                rec.release()
                rec = t
            }
            rec.keep()

            val kc = Imgproc.getStructuringElement(
                Imgproc.MORPH_ELLIPSE, Size(oddSize(9 * s), oddSize(9 * s))
            ).keep()
            Imgproc.morphologyEx(rec, rec, Imgproc.MORPH_CLOSE, kc)

            // lấp lỗ bên trong logo
            val contours = ArrayList<MatOfPoint>()
            val recCopy = rec.clone().keep()
            Imgproc.findContours(recCopy, contours, mat(), Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)
            val filled = Mat.zeros(rec.size(), CvType.CV_8UC1).keep()
            Imgproc.drawContours(filled, contours, -1, Scalar(255.0), Imgproc.FILLED)

            // nở thêm để phủ cả vầng sáng
            val kd = Imgproc.getStructuringElement(
                Imgproc.MORPH_ELLIPSE, Size(oddSize(7 * s), oddSize(7 * s))
            ).keep()
            Imgproc.dilate(filled, filled, kd, Point(-1.0, -1.0), 2)
            filled.copyTo(out)
        }
        return out
    }
}
