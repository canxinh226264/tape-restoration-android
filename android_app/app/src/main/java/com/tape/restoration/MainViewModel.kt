package com.tape.restoration

import android.app.Application
import android.content.ContentValues
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.tape.restoration.data.TestDatasetRepository
import com.tape.restoration.data.TestImageItem
import com.tape.restoration.ml.BenchmarkCase
import com.tape.restoration.ml.BenchmarkResult
import com.tape.restoration.ml.BenchmarkRunner
import com.tape.restoration.ml.ComputeMode
import com.tape.restoration.ml.ImageMetrics
import com.tape.restoration.ml.MapEvaluator
import com.tape.restoration.ml.MapScore
import com.tape.restoration.ml.RestoreResult
import com.tape.restoration.ml.TapeRestorer
import com.tape.restoration.ml.TapeSession
import com.tape.restoration.ml.YoloEngine
import com.tape.restoration.ml.YoloOutput
import com.tape.restoration.ml.YoloOverlay
import com.tape.restoration.ml.YoloTask
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.receiveAsFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.Executors
import kotlin.math.max

class SourceImage(
    val name: String,
    val bitmap: Bitmap,
    val item: TestImageItem?, // null: picked from the phone, so no clean image and no labels
    val clean: Bitmap?,
    val originalSize: String? // set when the photo had to be downscaled to fit in memory
)

class Quality(val psnrBefore: Double, val psnrAfter: Double, val ssimBefore: Double, val ssimAfter: Double)

class RestoreOutcome(val result: RestoreResult, val quality: Quality?)

class YoloSide(val overlay: Bitmap?, val visibleCount: Int, val elapsedMs: Double, val score: MapScore?)

class YoloOutcome(val task: YoloTask, val before: YoloSide, val after: YoloSide, val clean: YoloSide?)

class BatchRow(
    val name: String, val psnrBefore: Double?, val psnrAfter: Double?,
    val before: MapScore, val after: MapScore, val clean: MapScore
)

class BatchOutcome(val task: YoloTask, val rows: List<BatchRow>, val overall: BatchRow, val images: Int, val backend: String)

data class JobStatus(val title: String, val done: Int = 0, val total: Int = 0)

data class UiState(
    val degradation: String,
    val source: SourceImage? = null,
    val mode: ComputeMode = ComputeMode.AUTO,
    val restore: RestoreOutcome? = null,
    val yolo: YoloOutcome? = null,
    val batch: Map<YoloTask, BatchOutcome> = emptyMap(),
    val benchmark: Map<BenchmarkCase, BenchmarkResult> = emptyMap(),
    val job: JobStatus? = null
)

/**
 * Owns every model and long-running job, so results survive activity recreation.
 *
 * All inference runs on one dedicated thread: the GPU delegate has to be created, invoked and
 * destroyed on the same thread, which a shared pool such as Dispatchers.Default cannot guarantee.
 */
class MainViewModel(app: Application) : AndroidViewModel(app) {

    val repository = TestDatasetRepository(app)

    private val mlThread = Executors.newSingleThreadExecutor { Thread(it, "tape-ml") }.asCoroutineDispatcher()
    private val restorer = TapeRestorer(app)
    private val benchmarkRunner = BenchmarkRunner(app)
    private val yolo = YoloTask.entries.associateWith { YoloEngine(app, it) }

    /** Restored test images for the current mode, so measuring both mAPs restores each image once. */
    private val restoredCache = HashMap<String, RestoreResult>()
    private var cacheMode: ComputeMode? = null

    private val _state = MutableStateFlow(UiState(degradation = repository.degradationTypes.first()))
    val state = _state.asStateFlow()

    private val _messages = Channel<String>(Channel.BUFFERED)
    val messages = _messages.receiveAsFlow()

    private var loadJob: Job? = null
    private var currentJob: Job? = null
    private val busy get() = currentJob?.isCompleted == false

    init {
        selectDegradation(state.value.degradation)
    }

    // ---- Image selection ------------------------------------------------------------------------

    fun selectDegradation(type: String) {
        if (!busy) selectItem(repository.getItemsByDegradation(type).first())
    }

    fun selectItem(item: TestImageItem) = load(item.degradationType) {
        val index = repository.getItemsByDegradation(item.degradationType).indexOf(item) + 1
        SourceImage(
            name = "${repository.degradationNames[item.degradationType]}, ảnh $index",
            bitmap = repository.loadDegradedBitmap(item),
            item = item,
            clean = repository.loadCleanBitmap(item),
            originalSize = null
        )
    }

    fun selectPhoto(uri: Uri) = load(state.value.degradation) {
        var original: String? = null
        val source = ImageDecoder.createSource(getApplication<Application>().contentResolver, uri)
        // ImageDecoder also applies the EXIF rotation, which BitmapFactory ignores.
        val bitmap = ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
            decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
            val longest = max(info.size.width, info.size.height)
            if (longest > MAX_PHOTO_SIDE) {
                original = "${info.size.width}×${info.size.height}"
                val scale = MAX_PHOTO_SIDE.toFloat() / longest
                decoder.setTargetSize(
                    max(1, (info.size.width * scale).toInt()), max(1, (info.size.height * scale).toInt())
                )
            }
        }
        SourceImage("Ảnh từ máy", bitmap.copy(Bitmap.Config.ARGB_8888, false), null, null, original)
    }

    private fun load(degradation: String, read: () -> SourceImage) {
        if (busy) return
        loadJob?.cancel()
        loadJob = viewModelScope.launch {
            try {
                val image = withContext(Dispatchers.IO) { read() }
                _state.update { it.copy(degradation = degradation, source = image, restore = null, yolo = null) }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Cannot open image", e)
                _messages.send("Không mở được ảnh này. Hãy thử ảnh khác (JPG, PNG, WebP, HEIC).")
            }
        }
    }

    fun selectMode(mode: ComputeMode) {
        if (!busy) _state.update { it.copy(mode = mode) }
    }

    // ---- Jobs -----------------------------------------------------------------------------------

    fun restore() {
        val source = state.value.source ?: return
        launchJob("Đang nạp mô hình TAPE") { restoreSource(source) }
    }

    fun evaluateCurrent(task: YoloTask) {
        val source = state.value.source ?: return
        launchJob("Đang chuẩn bị ${task.title.lowercase()}") {
            val restored = state.value.restore ?: restoreSource(source)
            val engine = yolo.getValue(task)

            fun side(bitmap: Bitmap, title: String, withOverlay: Boolean): YoloSide {
                ensureActive()
                report("${task.title}: $title")
                val out = engine.predict(bitmap)
                return YoloSide(
                    overlay = if (withOverlay) YoloOverlay.draw(bitmap, out.visible, repository.cocoClasses) else null,
                    visibleCount = out.visible.size,
                    elapsedMs = out.elapsedMs,
                    score = source.item?.let { MapEvaluator.score(listOf(match(task, out, it, bitmap))) }
                )
            }

            val outcome = YoloOutcome(
                task,
                before = side(source.bitmap, "ảnh suy thoái", true),
                after = side(restored.result.bitmap, "ảnh đã khôi phục", true),
                clean = source.clean?.let { side(it, "ảnh sạch", false) }
            )
            _state.update { it.copy(yolo = outcome) }
        }
    }

    fun evaluateAll(task: YoloTask) = launchJob("Đang chuẩn bị đo mAP") {
        class Entry(
            val type: String, val psnrBefore: Double, val psnrAfter: Double,
            val before: MapEvaluator.ImageResult, val after: MapEvaluator.ImageResult, val clean: MapEvaluator.ImageResult
        )

        val engine = yolo.getValue(task)
        val mode = state.value.mode
        val items = repository.items
        var backend = ""
        val entries = items.mapIndexed { i, item ->
            report("${task.title}: ảnh ${i + 1}/${items.size}", i, items.size)
            val degraded = repository.loadDegradedBitmap(item)
            val clean = repository.loadCleanBitmap(item)
            val restored = cachedRestore(item, degraded, mode)
            backend = restored.placement.label
            fun evaluate(b: Bitmap): MapEvaluator.ImageResult {
                ensureActive()
                return match(task, engine.predict(b), item, b)
            }
            Entry(
                item.degradationType,
                ImageMetrics.psnr(degraded, clean), ImageMetrics.psnr(restored.bitmap, clean),
                evaluate(degraded), evaluate(restored.bitmap), evaluate(clean)
            )
        }

        fun row(name: String, group: List<Entry>) = BatchRow(
            name,
            group.map { it.psnrBefore }.average(), group.map { it.psnrAfter }.average(),
            MapEvaluator.score(group.map { it.before }),
            MapEvaluator.score(group.map { it.after }),
            MapEvaluator.score(group.map { it.clean })
        )

        val outcome = BatchOutcome(
            task,
            rows = repository.degradationTypes.map { t -> row(repository.degradationNames.getValue(t), entries.filter { it.type == t }) },
            overall = row("Cả 5 loại", entries),
            images = items.size,
            backend = backend
        )
        _state.update { it.copy(batch = it.batch + (task to outcome)) }
    }

    fun benchmark(cases: List<BenchmarkCase>) = launchJob("Đang chuẩn bị đo tốc độ") {
        restorer.close() // free GPU memory held by the restore tab
        for (case in cases) {
            _state.update { it.copy(benchmark = it.benchmark - case) }
            report("${case.title}: đang nạp mô hình")
            if (case != BenchmarkCase.CPU) {
                reportFirstGpuLoad("${case.title}: đang nạp mô hình", partial = case == BenchmarkCase.PARTIAL_GPU)
            }
            val result = benchmarkRunner.run(case) { phase, done, total ->
                ensureActive()
                report("${case.title}: ${phase.lowercase()} ${done + 1}/$total", done, total)
            }
            _state.update { it.copy(benchmark = it.benchmark + (case to result)) }
        }
    }

    fun cancelJob() {
        currentJob?.cancel()
    }

    fun saveRestored() {
        val source = state.value.source ?: return
        val bitmap = state.value.restore?.result?.bitmap ?: return
        viewModelScope.launch {
            val message = withContext(Dispatchers.IO) {
                val resolver = getApplication<Application>().contentResolver
                val name = "tape_${source.item?.id ?: "photo"}_${System.currentTimeMillis()}.png"
                val values = ContentValues().apply {
                    put(MediaStore.Images.Media.DISPLAY_NAME, name)
                    put(MediaStore.Images.Media.MIME_TYPE, "image/png")
                    put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/TAPE")
                    put(MediaStore.Images.Media.IS_PENDING, 1)
                }
                var uri: Uri? = null
                try {
                    uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)!!
                    resolver.openOutputStream(uri)!!.use { check(bitmap.compress(Bitmap.CompressFormat.PNG, 100, it)) }
                    resolver.update(uri, ContentValues().apply { put(MediaStore.Images.Media.IS_PENDING, 0) }, null, null)
                    "Đã lưu vào thư viện ảnh: Pictures/TAPE/$name"
                } catch (e: Exception) {
                    Log.e(TAG, "Cannot save image", e)
                    uri?.let { resolver.delete(it, null, null) }
                    "Chưa lưu được ảnh. Kiểm tra dung lượng trống rồi thử lại."
                }
            }
            _messages.send(message)
        }
    }

    // ---- Helpers (ML thread) ----------------------------------------------------------------------

    private fun CoroutineScope.restoreSource(source: SourceImage): RestoreOutcome {
        val mode = state.value.mode
        if (mode != ComputeMode.CPU) reportFirstGpuLoad("Đang nạp mô hình TAPE", partial = mode == ComputeMode.PARTIAL_GPU)
        val result = restorer.restore(source.bitmap, mode) { done, total ->
            ensureActive()
            report("Đang khôi phục: mảnh $done/$total", done, total)
        }
        source.item?.let { remember(it, mode, result) }
        val quality = source.clean?.let {
            Quality(
                ImageMetrics.psnr(source.bitmap, it), ImageMetrics.psnr(result.bitmap, it),
                ImageMetrics.ssim(source.bitmap, it), ImageMetrics.ssim(result.bitmap, it)
            )
        }
        return RestoreOutcome(result, quality).also { outcome -> _state.update { it.copy(restore = outcome) } }
    }

    private fun CoroutineScope.cachedRestore(item: TestImageItem, bitmap: Bitmap, mode: ComputeMode): RestoreResult {
        if (cacheMode == mode) restoredCache[item.id]?.let { return it }
        return restorer.restore(bitmap, mode) { _, _ -> ensureActive() }.also { remember(item, mode, it) }
    }

    private fun remember(item: TestImageItem, mode: ComputeMode, result: RestoreResult) {
        if (cacheMode != mode) {
            restoredCache.clear()
            cacheMode = mode
        }
        restoredCache[item.id] = result
    }

    private fun match(task: YoloTask, out: YoloOutput, item: TestImageItem, bitmap: Bitmap) =
        MapEvaluator.evaluate(task, out.predictions, item.annotations, bitmap.width, bitmap.height)

    private fun reportFirstGpuLoad(title: String, partial: Boolean) {
        if (!TapeSession.isCompiledForGpu(getApplication<Application>(), partial)) report("$title, lần đầu trên GPU có thể mất hơn 10 giây")
    }

    private fun report(title: String, done: Int = 0, total: Int = 0) =
        _state.update { it.copy(job = JobStatus(title, done, total)) }

    private fun launchJob(title: String, block: suspend CoroutineScope.() -> Unit) {
        if (busy) return
        report(title)
        currentJob = viewModelScope.launch {
            try {
                withContext(mlThread, block)
            } catch (e: CancellationException) {
                _messages.trySend("Đã hủy.")
                throw e
            } catch (e: Throwable) { // includes OutOfMemoryError on very large photos
                Log.e(TAG, "Job failed: $title", e)
                _messages.trySend(
                    if (e is OutOfMemoryError) "Không đủ bộ nhớ. Hãy chọn ảnh nhỏ hơn."
                    else "Có lỗi khi xử lý: ${e.message ?: e.javaClass.simpleName}"
                )
            } finally {
                _state.update { it.copy(job = null) }
            }
        }
    }

    override fun onCleared() {
        // Delegates must be closed on the thread that created them, after the running tile ends.
        mlThread.executor.execute {
            restorer.close()
            yolo.values.forEach { it.close() }
        }
        mlThread.close()
    }

    private companion object {
        const val TAG = "MainViewModel"
        const val MAX_PHOTO_SIDE = 4096
    }
}
