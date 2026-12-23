package com.tape.restoration

import android.content.res.ColorStateList
import android.graphics.Color
import android.os.Build
import android.os.Bundle
import android.util.TypedValue
import android.view.View
import android.view.ViewGroup
import android.widget.ImageView
import android.widget.LinearLayout
import androidx.activity.SystemBarStyle
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.isVisible
import androidx.core.view.updatePadding
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import com.google.android.material.chip.Chip
import com.google.android.material.imageview.ShapeableImageView
import com.google.android.material.shape.ShapeAppearanceModel
import com.google.android.material.snackbar.Snackbar
import com.tape.restoration.data.TestImageItem
import com.tape.restoration.ml.BenchmarkCase
import com.tape.restoration.ml.BenchmarkResult
import com.tape.restoration.ml.BenchmarkRunner
import com.tape.restoration.ml.ComputeMode
import com.tape.restoration.ml.MapScore
import com.tape.restoration.ml.TapeRestorer
import com.tape.restoration.ml.YoloTask
import com.tape.restoration.ui.BenchmarkCard
import com.tape.restoration.ui.Cell
import com.tape.restoration.ui.MainViews
import com.tape.restoration.ui.addDetail
import com.tape.restoration.ui.addTable
import com.tape.restoration.ui.addText
import com.tape.restoration.ui.dp
import com.tape.restoration.ui.duration
import com.tape.restoration.ui.format
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : AppCompatActivity() {

    private lateinit var ui: MainViews
    private lateinit var model: MainViewModel
    private var rendered: UiState? = null

    private val photoPicker = registerForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) model.selectPhoto(uri)
    }

    private val modeButtons by lazy {
        with(ui.restorePage) {
            mapOf(
                ComputeMode.AUTO to modeAuto, ComputeMode.FULL_GPU to modeGpu,
                ComputeMode.PARTIAL_GPU to modePartial, ComputeMode.CPU to modeCpu
            )
        }
    }
    private val benchmarkCards by lazy {
        with(ui.benchmarkPage) {
            mapOf(
                BenchmarkCase.FULL_GPU to fullGpuCard, BenchmarkCase.PARTIAL_GPU to partialGpuCard,
                BenchmarkCase.CPU to cpuCard
            )
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        // The app is always light, so the system bars need dark icons even in system dark mode.
        val bars = SystemBarStyle.light(Color.TRANSPARENT, Color.TRANSPARENT)
        enableEdgeToEdge(statusBarStyle = bars, navigationBarStyle = bars)
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        ui = MainViews(findViewById(R.id.root))
        model = ViewModelProvider(this)[MainViewModel::class.java]

        ViewCompat.setOnApplyWindowInsetsListener(ui.root) { view, insets ->
            val safe = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
            view.updatePadding(left = safe.left, top = safe.top, right = safe.right)
            insets // the bottom inset is consumed by the navigation bar itself
        }

        setUpNavigation()
        setUpRestorePage()
        setUpEvaluatePage()
        setUpBenchmarkPage()
        ui.cancelButton.setOnClickListener { model.cancelJob() }

        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                launch { model.state.collect(::render) }
                launch {
                    model.messages.collect {
                        Snackbar.make(ui.root, it, Snackbar.LENGTH_LONG).setAnchorView(ui.navigation).show()
                    }
                }
            }
        }
    }

    private fun setUpNavigation() {
        ui.navigation.setOnItemSelectedListener { item ->
            ui.restorePage.root.isVisible = item.itemId == R.id.nav_restore
            ui.evaluatePage.root.isVisible = item.itemId == R.id.nav_evaluate
            ui.benchmarkPage.root.isVisible = item.itemId == R.id.nav_benchmark
            true
        }
    }

    // ---- Restore --------------------------------------------------------------------------------

    private fun setUpRestorePage() = with(ui.restorePage) {
        for (type in model.repository.degradationTypes) {
            val chip = layoutInflater.inflate(R.layout.item_chip, degradationChips, false) as Chip
            chip.id = View.generateViewId()
            chip.tag = type
            chip.text = model.repository.degradationNames[type]
            chip.setOnClickListener { model.selectDegradation(type) }
            degradationChips.addView(chip)
        }
        for ((mode, button) in modeButtons) {
            button.setOnClickListener { model.selectMode(mode) }
            // Four labels share one row: shrink instead of cutting them off at large font sizes.
            button.setAutoSizeTextTypeUniformWithConfiguration(8, 13, 1, TypedValue.COMPLEX_UNIT_SP)
        }
        restoreButton.setOnClickListener { model.restore() }
        saveButton.setOnClickListener { model.saveRestored() }
    }

    private fun buildThumbnails(type: String) = with(ui.restorePage.thumbnails) {
        removeAllViews()
        val items = model.repository.getItemsByDegradation(type)
        for ((i, item) in items.withIndex()) {
            val view = thumbnail("Ảnh test ${i + 1}", item) { model.selectItem(item) }
            view.scaleType = ImageView.ScaleType.CENTER_CROP
            lifecycleScope.launch {
                view.setImageBitmap(withContext(Dispatchers.IO) { model.repository.loadThumbnail(item) })
            }
        }
        thumbnail("Chọn ảnh từ máy", null) {
            photoPicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
        }.apply {
            scaleType = ImageView.ScaleType.CENTER
            setImageResource(R.drawable.ic_add)
            imageTintList = ColorStateList.valueOf(getColor(R.color.primary))
            setBackgroundColor(getColor(R.color.primary_container))
        }
    }

    private fun LinearLayout.thumbnail(label: String, item: TestImageItem?, onClick: () -> Unit): ShapeableImageView {
        val view = ShapeableImageView(context)
        view.shapeAppearanceModel = ShapeAppearanceModel.builder(context, R.style.ThumbShape, 0).build()
        view.strokeColor = context.getColorStateList(R.color.thumb_stroke)
        view.strokeWidth = 3.dp(this).toFloat()
        val inset = (3.dp(this) + 1) / 2
        view.setPadding(inset, inset, inset, inset)
        view.contentDescription = label
        view.tag = item?.id
        view.setOnClickListener { onClick() }
        val params = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1f)
        if (childCount > 0) params.marginStart = 8.dp(this)
        addView(view, params)
        return view
    }

    private fun renderRestore(state: UiState) = with(ui.restorePage) {
        val source = state.source
        val outcome = state.restore
        if (rendered?.degradation != state.degradation || thumbnails.childCount == 0) buildThumbnails(state.degradation)
        for (i in 0 until degradationChips.childCount) {
            val chip = degradationChips.getChildAt(i) as Chip
            chip.isChecked = chip.tag == state.degradation
        }
        for (i in 0 until thumbnails.childCount) {
            val view = thumbnails.getChildAt(i)
            view.isSelected = source != null && view.tag == source.item?.id
        }
        modeGroup.check(modeButtons.getValue(state.mode).id)

        degradationNote.text = if (source != null && source.item == null) {
            "Đang dùng ảnh từ máy"
        } else {
            model.repository.degradationDescriptions[state.degradation]
        }
        compare.setImages(source?.bitmap, outcome?.result?.bitmap)
        compare.contentDescription = if (outcome == null) "Ảnh trước khôi phục" else "So sánh ảnh trước và sau khôi phục"
        imageInfo.text = source?.let {
            val w = it.bitmap.width
            val h = it.bitmap.height
            val shrunk = if (it.originalSize == null) "" else " (thu nhỏ từ ${it.originalSize} cho vừa bộ nhớ)"
            "${it.name}: $w×$h$shrunk, cần ${TapeRestorer.tileCount(w, h)} mảnh 256×256"
        }

        resultCard.isVisible = outcome != null
        if (outcome == null || rendered?.restore === outcome) return@with
        val result = outcome.result
        figures.removeAllViews()
        outcome.quality?.let { q ->
            addFigure("PSNR", format("%.2f dB", q.psnrAfter), format("%+.2f dB", q.psnrAfter - q.psnrBefore), q.psnrAfter >= q.psnrBefore)
            addFigure("SSIM", format("%.3f", q.ssimAfter), format("%+.3f", q.ssimAfter - q.ssimBefore), q.ssimAfter >= q.ssimBefore)
        }
        addFigure("Thời gian", duration(result.totalMs), "${duration(result.inferenceMs / result.tiles)}/mảnh", null)

        resultDetails.removeAllViews()
        outcome.quality?.let {
            resultDetails.addDetail("Trước khôi phục", format("%.2f dB, SSIM %.3f", it.psnrBefore, it.ssimBefore))
        }
        resultDetails.addDetail("Chia mảnh", "${result.cols} × ${result.rows} = ${result.tiles} mảnh 256×256")
        resultDetails.addDetail("Ảnh ghép lại", "${result.bitmap.width}×${result.bitmap.height}")
        resultDetails.addDetail("Nơi chạy", "${result.placement.label} (${result.placement.detail})")
        result.fallbackReason?.let { resultDetails.addDetail("Ghi chú", it) }
        if (outcome.quality == null) resultDetails.addDetail("PSNR, SSIM", "Không tính được vì ảnh từ máy không có ảnh sạch để so")
    }

    private fun addFigure(label: String, value: String, note: String, better: Boolean?) {
        val column = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        column.addText(label, R.style.Text_Note)
        column.addText(value, R.style.Text_Figure)
        val color = when (better) {
            null -> R.color.text_secondary
            true -> R.color.better
            false -> R.color.worse
        }
        column.addText(note, R.style.Text_Note, color)
        ui.restorePage.figures.addView(column, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
    }

    // ---- YOLO -----------------------------------------------------------------------------------

    private fun setUpEvaluatePage() = with(ui.evaluatePage) {
        batchNote.text = "${model.repository.items.size} ảnh từ các bộ dữ liệu thật, ${model.repository.degradationTypes.size} loại suy thoái. " +
            "Nhãn là kết quả của YOLOv8x trên ảnh sạch. Ảnh được khôi phục trước rồi mới đo."
        batchDetectButton.setOnClickListener { model.evaluateAll(YoloTask.DETECT) }
        batchSegmentButton.setOnClickListener { model.evaluateAll(YoloTask.SEGMENT) }
        detectButton.setOnClickListener { model.evaluateCurrent(YoloTask.DETECT) }
        segmentButton.setOnClickListener { model.evaluateCurrent(YoloTask.SEGMENT) }
    }

    private fun renderEvaluate(state: UiState) = with(ui.evaluatePage) {
        for ((task, container) in listOf(YoloTask.DETECT to batchDetectResult, YoloTask.SEGMENT to batchSegmentResult)) {
            val outcome = state.batch[task]
            if (rendered != null && rendered?.batch?.get(task) === outcome) continue
            container.removeAllViews()
            if (outcome != null) showBatch(container, outcome)
        }

        currentImage.text = state.source?.let {
            val labels = it.item?.let { item -> "${item.annotations.size} đối tượng có nhãn" } ?: "không có nhãn nên không tính được mAP"
            "${it.name} (chọn ở tab Khôi phục), $labels"
        }
        val outcome = state.yolo
        singleResult.isVisible = outcome != null
        if (outcome == null || rendered?.yolo === outcome) return@with
        val noun = if (outcome.task == YoloTask.DETECT) "đối tượng" else "vùng"
        beforeCaption.text = "Trước khôi phục: ${outcome.before.visibleCount} $noun, ${duration(outcome.before.elapsedMs)}"
        afterCaption.text = "Sau khôi phục: ${outcome.after.visibleCount} $noun, ${duration(outcome.after.elapsedMs)}"
        beforeImage.setImageBitmap(outcome.before.overlay)
        afterImage.setImageBitmap(outcome.after.overlay)
        beforeImage.contentDescription = "Kết quả YOLO trước khôi phục"
        afterImage.contentDescription = "Kết quả YOLO sau khôi phục"

        singleTable.removeAllViews()
        val before = outcome.before.score
        val after = outcome.after.score
        if (before != null && after != null) {
            fun row(name: String, pick: (MapScore) -> Double) = listOf(
                Cell(name), Cell(score(pick(before))), change(pick(before), pick(after)),
                Cell(outcome.clean?.score?.let { score(pick(it)) } ?: "–", R.color.text_secondary)
            )
            val metric = outcome.task.metric
            singleTable.addTable(
                listOf(
                    header("$metric mAP", "Trước", "Sau", "Ảnh sạch"),
                    row("@0.5") { it.map50 },
                    row("@0.5:0.95") { it.map5095 }
                ), topMargin = 12
            )
            singleTable.addText("mAP của một ảnh dao động mạnh. Để kết luận, hãy xem kết quả cả tập test.", R.style.Text_Note, topMargin = 4)
        }
    }

    private fun showBatch(container: LinearLayout, outcome: BatchOutcome) {
        val metric = outcome.task.metric
        fun table(title: String, pick: (MapScore) -> Double) {
            fun row(r: BatchRow, bold: Boolean) = listOf(
                Cell(r.name, bold = bold), Cell(score(pick(r.before)), bold = bold),
                change(pick(r.before), pick(r.after)), Cell(score(pick(r.clean)), R.color.text_secondary)
            )
            container.addTable(
                listOf(header(title, "Trước", "Sau", "Ảnh sạch")) +
                    outcome.rows.map { row(it, false) } + listOf(row(outcome.overall, true)),
                topMargin = 12
            )
        }
        table("$metric mAP@0.5") { it.map50 }
        table("$metric mAP@0.5:0.95") { it.map5095 }

        val o = outcome.overall
        val d50 = o.after.map50 - o.before.map50
        val d5095 = o.after.map5095 - o.before.map5095
        val (verdict, color) = when {
            d50 > 0 && d5095 > 0 -> "Khôi phục giúp tăng mAP" to R.color.better
            d50 < 0 && d5095 < 0 -> "Khôi phục làm giảm mAP" to R.color.worse
            else -> "Chưa thấy cải thiện rõ" to R.color.text_primary
        }
        container.addText(
            format("%s: @0.5 %+.3f, @0.5:0.95 %+.3f", verdict, d50, d5095), R.style.Text_Body, color, bold = true, topMargin = 8
        )
        container.addText(
            format("PSNR trung bình %.2f → %.2f dB. TAPE chạy: %s.", o.psnrBefore, o.psnrAfter, outcome.backend.replaceFirstChar { it.lowercase() }) +
                " Mỗi loại chỉ có ${outcome.images / outcome.rows.size} ảnh nên số của từng loại chỉ để tham khảo.",
            R.style.Text_Note, topMargin = 2
        )
    }

    private fun header(vararg names: String) = names.map { Cell(it) }
    private fun score(v: Double) = format("%.3f", v)
    private fun change(before: Double, after: Double) = when {
        after > before + 5e-4 -> Cell("▲ " + score(after), R.color.better, bold = true)
        after < before - 5e-4 -> Cell("▼ " + score(after), R.color.worse, bold = true)
        else -> Cell(score(after), bold = true)
    }

    // ---- Benchmark ------------------------------------------------------------------------------

    private fun setUpBenchmarkPage() = with(ui.benchmarkPage) {
        deviceInfo.text = "${Build.MANUFACTURER} ${Build.MODEL}, Android ${Build.VERSION.RELEASE}, " +
            "${Runtime.getRuntime().availableProcessors()} nhân CPU\n" +
            "Mô hình TAPE FP32, đầu vào 256×256. Mỗi tình huống chạy khởi động ${BenchmarkRunner.WARMUP_RUNS} lần " +
            "rồi lấy trung bình ${BenchmarkRunner.MEASURED_RUNS} lần."
        benchmarkAllButton.setOnClickListener { model.benchmark(BenchmarkCase.entries) }
        for ((case, card) in benchmarkCards) {
            card.title.text = case.title
            card.description.text = case.description
            card.runButton.contentDescription = "Đo: ${case.title}"
            card.runButton.setOnClickListener { model.benchmark(listOf(case)) }
        }
    }

    private fun renderBenchmark(state: UiState) {
        val results = state.benchmark
        if (rendered != null && rendered?.benchmark === results) return
        for ((case, card) in benchmarkCards) showBenchmark(card, case, results)

        val full = results[BenchmarkCase.FULL_GPU]
        val partial = results[BenchmarkCase.PARTIAL_GPU]
        ui.benchmarkPage.verdict.isVisible = full != null && partial != null
        ui.benchmarkPage.verdict.text = when {
            full is BenchmarkResult.Success -> "Máy này chạy được mô hình hoàn toàn trên GPU."
            partial is BenchmarkResult.Success -> "Máy này chỉ chạy được một phần mô hình trên GPU."
            else -> "Máy này không chạy được mô hình trên GPU, phải dùng CPU."
        }
    }

    private fun showBenchmark(card: BenchmarkCard, case: BenchmarkCase, results: Map<BenchmarkCase, BenchmarkResult>) {
        card.details.removeAllViews()
        card.rawError.isVisible = false
        card.figure.isVisible = true
        when (val r = results[case]) {
            null -> card.figure.isVisible = false
            is BenchmarkResult.Failure -> {
                card.figure.text = "Không chạy được"
                card.details.addDetail("Lý do", r.reason)
                card.rawError.isVisible = r.rawError.isNotEmpty()
                card.rawError.text = "Thông báo gốc của TFLite:\n${r.rawError}"
            }
            is BenchmarkResult.Success -> {
                card.figure.text = format("%.1f ms", r.stats.avgMs)
                val cpu = (results[BenchmarkCase.CPU] as? BenchmarkResult.Success)?.stats?.avgMs
                if (case != BenchmarkCase.CPU && cpu != null) {
                    val ratio = cpu / r.stats.avgMs
                    card.details.addDetail(
                        "So với CPU", if (ratio >= 1) format("nhanh gấp %.1f lần", ratio) else format("chậm hơn %.1f lần", 1 / ratio)
                    )
                }
                card.details.addDetail("Nhanh nhất, chậm nhất", format("%.1f ms, %.1f ms", r.stats.minMs, r.stats.maxMs))
                card.details.addDetail("Độ lệch chuẩn", format("%.1f ms", r.stats.stdMs))
                card.details.addDetail("Phân bổ thực tế", r.placement.detail)
                card.details.addDetail("Thời gian nạp mô hình", duration(r.loadMs))
                r.maxDiffVsCpu?.let { card.details.addDetail("Sai khác lớn nhất so với CPU", if (it < 1e-5f) "dưới 0,00001 (thang 0–1)" else format("%.5f (thang 0–1)", it)) }
            }
        }
    }

    // ---- Shared ---------------------------------------------------------------------------------

    private fun render(state: UiState) {
        renderRestore(state)
        renderEvaluate(state)
        renderBenchmark(state)

        val job = state.job
        ui.jobBar.isVisible = job != null
        if (job != null) {
            ui.jobText.text = job.title
            val determinate = job.total > 0
            if (ui.jobProgress.isIndeterminate == determinate) {
                ui.jobProgress.isVisible = false // the indicator only switches mode while hidden
                ui.jobProgress.isIndeterminate = !determinate
                ui.jobProgress.isVisible = true
            }
            if (determinate) {
                ui.jobProgress.max = job.total
                ui.jobProgress.setProgressCompat(job.done, false)
            }
        }
        if (rendered == null || (rendered?.job != null) != (job != null)) setControlsEnabled(job == null)
        rendered = state
    }

    /** Everything that would change the inputs of a running job is locked until it ends. */
    private fun setControlsEnabled(enabled: Boolean) {
        val restore = ui.restorePage
        val evaluate = ui.evaluatePage
        val controls = buildList<View> {
            for (i in 0 until restore.degradationChips.childCount) add(restore.degradationChips.getChildAt(i))
            for (i in 0 until restore.thumbnails.childCount) add(restore.thumbnails.getChildAt(i))
            addAll(modeButtons.values)
            add(restore.restoreButton)
            add(evaluate.batchDetectButton)
            add(evaluate.batchSegmentButton)
            add(evaluate.detectButton)
            add(evaluate.segmentButton)
            add(ui.benchmarkPage.benchmarkAllButton)
            for (card in benchmarkCards.values) add(card.runButton)
        }
        for (view in controls) view.isEnabled = enabled
    }
}
