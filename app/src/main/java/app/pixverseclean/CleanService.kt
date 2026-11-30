package app.pixverseclean

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.os.SystemClock
import org.opencv.android.OpenCVLoader
import kotlin.concurrent.thread

/** Chạy hàng đợi video ở nền (foreground service) để không bị hệ thống tắt khi thoát app. */
class CleanService : Service() {

    private var wake: PowerManager.WakeLock? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(NotificationChannel(CH, "Xử lý video", NotificationManager.IMPORTANCE_LOW))
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val n = notif("Đang chuẩn bị…", 0)
        if (Build.VERSION.SDK_INT >= 29) {
            startForeground(1, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
        } else {
            startForeground(1, n)
        }
        if (Jobs.running) return START_NOT_STICKY
        Jobs.running = true
        Jobs.cancel = false

        wake = getSystemService(PowerManager::class.java)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "pixverseclean:job").also { it.acquire(3 * 60 * 60 * 1000L) }

        thread(name = "clean-worker") {
            try {
                if (!OpenCVLoader.initLocal()) {
                    Jobs.emit("Lỗi: không nạp được OpenCV", 0)
                    return@thread
                }
                var n0 = 0
                while (true) {
                    val job = Jobs.queue.poll() ?: break
                    n0++
                    val tag = "[$n0] "
                    try {
                        VideoCleaner(this, job.uri, job.mode, job.maskUri) { t, p ->
                            Jobs.emit(tag + t, p)
                            update(tag + t, p)
                        }.run()
                    } catch (e: CancelledException) {
                        Jobs.queue.clear()
                        Jobs.emit("Đã huỷ", 0)
                    } catch (e: Throwable) {
                        Jobs.emit(tag + "Lỗi: " + (e.message ?: e.javaClass.simpleName), 0)
                    }
                }
            } finally {
                Jobs.running = false
                wake?.let { if (it.isHeld) it.release() }
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf()
            }
        }
        return START_NOT_STICKY
    }

    private var lastNotify = 0L

    private fun update(text: String, percent: Int) {
        val now = SystemClock.elapsedRealtime()
        if (percent < 100 && now - lastNotify < 700) return     // tránh spam thông báo mỗi frame
        lastNotify = now
        getSystemService(NotificationManager::class.java).notify(1, notif(text, percent))
    }

    private fun notif(text: String, percent: Int): Notification =
        Notification.Builder(this, CH)
            .setSmallIcon(android.R.drawable.stat_sys_download)
            .setContentTitle("PixVerse Clean")
            .setContentText(text.substringBefore('\n'))
            .setStyle(Notification.BigTextStyle().bigText(text))
            .setProgress(100, percent, false)
            .setOngoing(true)
            .build()

    companion object {
        private const val CH = "clean"
    }
}
