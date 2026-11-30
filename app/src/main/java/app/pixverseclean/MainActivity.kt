package app.pixverseclean

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.PowerManager
import android.provider.Settings
import android.provider.OpenableColumns
import android.view.Gravity
import android.view.View
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.TextView
import androidx.core.content.ContextCompat

class MainActivity : Activity() {

    private val bg = Color.parseColor("#0E1116")
    private val card = Color.parseColor("#1A1F29")
    private val accent = Color.parseColor("#7C5CFF")
    private val textMain = Color.parseColor("#F2F4F8")
    private val textDim = Color.parseColor("#9AA3B2")

    private var mode = Mode.MIGAN
    private var maskUri: Uri? = null
    private lateinit var maskLabel: TextView
    private val modeButtons = LinkedHashMap<Mode, TextView>()
    private lateinit var status: TextView
    private lateinit var bar: ProgressBar
    private lateinit var log: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (Build.VERSION.SDK_INT >= 33) {
            requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), 1)
        }
        setContentView(buildUi())
        refreshModes()
    }

    override fun onResume() {
        super.onResume()
        Jobs.listener = { text, percent ->
            status.text = text
            bar.progress = percent
            val head = text.substringBefore('\n')
            if (head.contains("Xong") || head.contains("Lỗi") || head.contains("Cảnh báo") || head == "Đã huỷ") {
                log.append(head + "\n")
            }
        }
    }

    override fun onPause() {
        super.onPause()
        Jobs.listener = null
    }

    // ------------------------------------------------------------------ UI
    private fun buildUi(): View {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(bg)
            setPadding(dp(20), dp(48), dp(20), dp(24))
        }

        root.addView(label("PixVerse Clean", 26f, textMain, bold = true))
        root.addView(label("Xoá watermark PixVerse.ai khỏi video: MI-GAN (AI, GPU) hoặc inpainting cổ điển.", 14f, textDim).apply {
            setPadding(0, dp(6), 0, dp(20))
        })

        root.addView(label("CHẾ ĐỘ", 12f, textDim, bold = true))
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(0, dp(8), 0, dp(16))
        }
        for (m in Mode.values()) {
            val b = pill(m.label) { mode = m; refreshModes(); prefetch(m) }
            modeButtons[m] = b
            row.addView(b, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(8) })
        }
        root.addView(row)

        root.addView(label("VIDEO MASK (tuỳ chọn)", 12f, textDim, bold = true))
        maskLabel = label("", 13f, textMain).apply { setPadding(0, dp(6), 0, dp(8)) }
        root.addView(maskLabel)
        val mrow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        mrow.addView(pill("Chọn video mask") { pickMask() }, LinearLayout.LayoutParams(0, -2, 1f).apply { rightMargin = dp(8) })
        mrow.addView(pill("Bỏ mask") { maskUri = null; refreshMask() }, LinearLayout.LayoutParams(0, -2, 1f))
        root.addView(mrow, LinearLayout.LayoutParams(-1, -2).apply { bottomMargin = dp(16) })
        refreshMask()

        root.addView(pill("Chọn video để xử lý", accent, Color.WHITE) { pick() })
        root.addView(pill("Cho phép chạy ngầm (tắt tối ưu pin)", card, textDim) { allowBackground() },
            LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(8) })

        bar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
            progressTintList = android.content.res.ColorStateList.valueOf(accent)
        }
        root.addView(bar, LinearLayout.LayoutParams(-1, dp(8)).apply { topMargin = dp(20) })

        status = label("Sẵn sàng", 14f, textMain).apply { setPadding(0, dp(10), 0, dp(10)) }
        root.addView(status)

        root.addView(pill("Huỷ hàng đợi", card, textDim) { Jobs.cancel = true })

        log = label("", 12f, textDim).apply { setPadding(0, dp(16), 0, 0) }
        root.addView(log)

        return ScrollView(this).apply {
            setBackgroundColor(bg)
            addView(root)
        }
    }

    private fun refreshMask() {
        val u = maskUri
        maskLabel.text = if (u == null) "Không dùng · tự dò watermark"
        else "Dùng mask: " + (nameOf(u) ?: "video mask") + "\n(áp dụng y nguyên, frame i của mask = frame i của video)"
    }

    private fun nameOf(u: Uri): String? =
        contentResolver.query(u, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getString(0) else null
        }

    private fun pickMask() {
        val i = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "video/*"
        }
        startActivityForResult(i, 11)
    }

    private fun refreshModes() {
        for ((m, b) in modeButtons) {
            val on = m == mode
            b.text = m.label + (m.model?.let { if (ModelStore.has(this, it)) "  ✓ đã tải" else "  ⬇ ${it.sizeMb} MB" } ?: "")
            (b.background as GradientDrawable).apply {
                setColor(if (on) accent else card)
                setStroke(dp(1), if (on) accent else Color.parseColor("#2A3140"))
            }
            b.setTextColor(if (on) Color.WHITE else textDim)
        }
    }

    private fun prefetch(m: Mode) {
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

    private fun pill(text: String, bgColor: Int = card, fg: Int = textDim, onClick: () -> Unit): TextView =
        TextView(this).apply {
            this.text = text
            setTextColor(fg)
            textSize = 15f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setPadding(dp(18), dp(14), dp(18), dp(14))
            background = GradientDrawable().apply {
                cornerRadius = dp(14).toFloat()
                setColor(bgColor)
            }
            isClickable = true
            setOnClickListener { onClick() }
        }

    private fun label(t: String, size: Float, color: Int, bold: Boolean = false) = TextView(this).apply {
        text = t
        textSize = size
        setTextColor(color)
        if (bold) typeface = Typeface.DEFAULT_BOLD
    }

    private fun allowBackground() {
        val pm = getSystemService(PowerManager::class.java)
        if (pm.isIgnoringBatteryOptimizations(packageName)) {
            status.text = "Đã cho phép chạy ngầm"
            return
        }
        runCatching {
            startActivity(
                Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS, Uri.parse("package:$packageName"))
            )
        }
    }

    private fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()

    // ------------------------------------------------------------------ chọn video
    private fun pick() {
        val i = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "video/*"
            putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true)
        }
        startActivityForResult(i, 10)
    }

    @Deprecated("Deprecated in Java")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == 11) {
            val mu = data?.data
            if (resultCode == RESULT_OK && mu != null) {
                runCatching { contentResolver.takePersistableUriPermission(mu, Intent.FLAG_GRANT_READ_URI_PERMISSION) }
                maskUri = mu
                refreshMask()
            }
            return
        }
        if (requestCode != 10 || resultCode != RESULT_OK || data == null) return
        val uris = ArrayList<Uri>()
        data.data?.let { uris.add(it) }
        data.clipData?.let { c -> for (k in 0 until c.itemCount) uris.add(c.getItemAt(k).uri) }
        if (uris.isEmpty()) return
        for (u in uris) {
            runCatching { contentResolver.takePersistableUriPermission(u, Intent.FLAG_GRANT_READ_URI_PERMISSION) }
            Jobs.queue.add(Job(u, mode, maskUri))
        }
        Jobs.cancel = false
        status.text = "Đã thêm ${uris.size} video vào hàng đợi"
        ContextCompat.startForegroundService(this, Intent(this, CleanService::class.java))
    }
}
