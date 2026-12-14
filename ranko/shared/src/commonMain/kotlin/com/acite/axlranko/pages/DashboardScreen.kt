package com.acite.axlranko.pages

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.VerticalScrollbar
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.focusable
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollbarAdapter
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.KeyboardArrowRight
import androidx.compose.material.icons.automirrored.filled.Send
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.ChevronLeft
import androidx.compose.material.icons.filled.ChevronRight
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Image
import androidx.compose.material.icons.filled.KeyboardArrowDown
import androidx.compose.material.icons.filled.PushPin
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Save
import androidx.compose.material.icons.filled.Star
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material.icons.outlined.PushPin
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.material3.OutlinedTextField
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.foundation.border
import androidx.compose.ui.input.key.Key
import androidx.compose.ui.input.key.KeyEventType
import androidx.compose.ui.input.key.key
import androidx.compose.ui.input.key.onPreviewKeyEvent
import androidx.compose.ui.input.key.type
import androidx.compose.ui.input.pointer.PointerIcon
import androidx.compose.ui.input.pointer.pointerHoverIcon
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.positionInRoot
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.DpSize
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import com.acite.axlranko.ui.pointerIconHand
import com.acite.axlranko.ui.pointerIconNwseResize
import coil3.compose.AsyncImage
import com.acite.axlranko.model.CLEAR_SAMPLES_CONFIRM_TITLE
import com.acite.axlranko.model.ChartPickState
import com.acite.axlranko.model.CheckpointExport
import com.acite.axlranko.model.CheckpointItem
import com.acite.axlranko.model.CheckpointSend
import com.acite.axlranko.model.CheckpointSendResult
import com.acite.axlranko.model.clearSamplesConfirmText
import com.acite.axlranko.model.DashboardUiState
import com.acite.axlranko.model.GeneratedSampleJob
import com.acite.axlranko.model.MetricPoint
import com.acite.axlranko.model.RegenerateConfirm
import com.acite.axlranko.model.RegenerateError
import com.acite.axlranko.model.SampleClearResult
import com.acite.axlranko.model.SampleItem
import com.acite.axlranko.model.SamplePassKind
import com.acite.axlranko.model.SamplePassRequest
import com.acite.axlranko.model.UnpinnedClearResult
import com.acite.axlranko.pages.components.ChartCard
import com.acite.axlranko.pages.components.BlindTestDialog
import com.acite.axlranko.pages.components.ChartPickMarkers
import com.acite.axlranko.pages.components.ChartSeries
import com.acite.axlranko.pages.components.CheckpointRow
import com.acite.axlranko.pages.components.ClearedSamplesStatus
import com.acite.axlranko.pages.components.CompactMetric
import com.acite.axlranko.pages.components.DashboardSectionHeader
import com.acite.axlranko.pages.components.epochBoundaries
import com.acite.axlranko.pages.components.pinnedMarkerSteps
import com.acite.axlranko.pages.components.EvaluationDialog
import com.acite.axlranko.pages.components.PAGE_PANEL_MARGIN
import com.acite.axlranko.pages.components.evaluationRecallHeadline
import com.acite.axlranko.pages.components.HardwareSection
import com.acite.axlranko.pages.components.ImagePreviewOverlay
import com.acite.axlranko.pages.components.MetricCard
import com.acite.axlranko.pages.components.MultiSeriesChartCard
import com.acite.axlranko.pages.components.PANEL_CARD_PADDING
import com.acite.axlranko.pages.components.PreviewImage
import com.acite.axlranko.pages.components.regeneratingPaths
import com.acite.axlranko.pages.components.PANEL_MAX_HEIGHT
import com.acite.axlranko.pages.components.PANEL_MAX_WIDTH
import com.acite.axlranko.pages.components.PANEL_MIN_HEIGHT
import com.acite.axlranko.pages.components.PathChip
import com.acite.axlranko.pages.components.RunSelector
import com.acite.axlranko.pages.components.SampleBackendDialog
import com.acite.axlranko.pages.components.samplePassDetail
import com.acite.axlranko.pages.components.SamplePromptsEditorDialog
import com.acite.axlranko.pages.components.SamplingPromptsSection
import com.acite.axlranko.pages.components.SAMPLES_PER_ROW
import com.acite.axlranko.pages.components.SAMPLE_SLOT_SPACING
import com.acite.axlranko.pages.components.SAMPLE_THUMB_ASPECT
import com.acite.axlranko.pages.components.SampleSlot
import com.acite.axlranko.pages.components.STEP_CHART_AVG_LOSS
import com.acite.axlranko.pages.components.STEP_CHART_LEARNING_RATE
import com.acite.axlranko.pages.components.STEP_CHART_TRAIN_LOSS
import com.acite.axlranko.pages.components.StepChartInteractionStore
import com.acite.axlranko.pages.components.TrainControlCard
import com.acite.axlranko.pages.components.batchProgressLabel
import com.acite.axlranko.pages.components.batchHeadline
import com.acite.axlranko.pages.components.batchRangeError
import com.acite.axlranko.pages.components.CheckpointLossSpark
import com.acite.axlranko.pages.components.CheckpointSparkMinHeight
import com.acite.axlranko.pages.components.CheckpointSparkWidth
import com.acite.axlranko.pages.components.MAX_PINNED_ROUNDS
import com.acite.axlranko.pages.components.SparkPoint
import com.acite.axlranko.pages.components.checkpointPanelWidth
import com.acite.axlranko.pages.components.smoothAvgLoss
import com.acite.axlranko.pages.components.checkpointRowKey
import com.acite.axlranko.pages.components.checkpointSteps
import com.acite.axlranko.pages.components.checkpointsInRange
import com.acite.axlranko.model.CheckpointSortMode
import com.acite.axlranko.pages.components.attachBlindTestLeaderboard
import com.acite.axlranko.pages.components.checkpointRowLabel
import com.acite.axlranko.pages.components.checkpointRows
import com.acite.axlranko.pages.components.computeLeaderboard
import com.acite.axlranko.pages.components.sortCheckpointRowsByBlindTest
import com.acite.axlranko.pages.components.cardEvaluation
import com.acite.axlranko.pages.components.clampPanelOrigin
import com.acite.axlranko.pages.components.clampPanelSize
import com.acite.axlranko.pages.components.displayedRun
import com.acite.axlranko.pages.components.generatedJobCaption
import com.acite.axlranko.pages.components.generatedJobProgress
import com.acite.axlranko.pages.components.generatedJobSetProgress
import com.acite.axlranko.pages.components.isEvaluation
import com.acite.axlranko.pages.components.nearestSampledStep
import com.acite.axlranko.pages.components.panelJobsForStep
import com.acite.axlranko.pages.components.placePanelOrigin
import com.acite.axlranko.pages.components.runningJob
import com.acite.axlranko.pages.components.runningBatch
import com.acite.axlranko.pages.components.rollingPopulationVariance
import com.acite.axlranko.pages.components.sampleColumns
import com.acite.axlranko.pages.components.sampleGroupLabels
import com.acite.axlranko.pages.components.sampleSetBadge
import com.acite.axlranko.pages.components.sampleSlotWidth
import com.acite.axlranko.pages.components.sampleSlotGroups
import com.acite.axlranko.pages.components.sampleSlots
import com.acite.axlranko.pages.components.sampleThumbWidth
import com.acite.axlranko.pages.components.samplesForStep
import com.acite.axlranko.pages.components.showsSampleSetBadges
import com.acite.axlranko.pages.components.trainingInfoAt
import com.acite.axlranko.ui.components.CapsuleButton
import com.acite.axlranko.ui.components.PorcelainCard
import com.acite.axlranko.ui.components.rankoFieldColors
import com.acite.axlranko.ui.isPortrait
import com.acite.axlranko.ui.theme.ChartVarianceLine
import com.acite.axlranko.ui.theme.rankoColors
import com.acite.axlranko.ui.theme.rankoTokens
import com.acite.axlranko.util.checkpointSubtitle
import com.acite.axlranko.util.formatFourDecimals
import com.acite.axlranko.util.formatScientificTwoDecimals
import dev.zacsweers.metrox.viewmodel.metroViewModel
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.floatOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonPrimitive
import com.acite.axlranko.data.BlobRef
import com.acite.axlranko.data.LocalThumbnailQuality
import kotlin.math.roundToInt

@Composable
fun DashboardScreen(
    viewModel: DashboardScreenViewModel = metroViewModel(),
    /** What a checkpoint card's "Send to Automation" hands the Automation page. */
    onSendToAutomation: (CheckpointSend) -> Unit = {},
) {
    val uiState by viewModel.uiState.collectAsState()

    if (uiState.errorMessage != null && !uiState.connected && uiState.latestStats.isEmpty()) {
        Box(
            modifier = Modifier.fillMaxSize().padding(32.dp),
            contentAlignment = Alignment.Center
        ) {
            PorcelainCard {
                Column(
                    modifier = Modifier.padding(18.dp),
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.spacedBy(16.dp)
                ) {
                    Icon(
                        Icons.Default.Warning,
                        contentDescription = "Error",
                        modifier = Modifier.size(64.dp),
                        tint = rankoColors.qualityRed
                    )
                    Text(
                        text = uiState.errorMessage!!,
                        color = rankoColors.text,
                        style = MaterialTheme.typography.titleLarge,
                        fontWeight = FontWeight.Bold
                    )
                    CapsuleButton(text = "Retry", onClick = { viewModel.retry() }, emphasized = true)
                }
            }
        }
        return
    }

    if (uiState.isLoading && !uiState.connected) {
        Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
            CircularProgressIndicator()
        }
        return
    }

    var dashboardOrigin by remember { mutableStateOf(Offset.Zero) }

    BoxWithConstraints(
        modifier = Modifier
            .fillMaxSize()
            .onGloballyPositioned { dashboardOrigin = it.positionInRoot() },
    ) {
        val portrait = isPortrait(maxWidth, maxHeight)
        Box(modifier = Modifier.fillMaxSize()) {
            val listState = rememberLazyListState()
            // One smooth of the run's Avg Loss and one of its Val/Avg_Loss. Every checkpoint card
            // marks its own step on the first and draws the second beside it in gray.
            val avgLossSpark = remember(uiState.metrics) {
                smoothAvgLoss(uiState.metrics["Train/Avg_Loss"].orEmpty())
            }
            val valAvgLossSpark = remember(uiState.metrics) {
                smoothAvgLoss(uiState.metrics["Val/Avg_Loss"].orEmpty())
            }
            val pinnedPaths = remember(uiState.checkpointPins) {
                uiState.checkpointPins.map { it.path }.toSet()
            }
            val rawCheckpointCards = remember(uiState.checkpoints, uiState.samples, uiState.generatedJobs, pinnedPaths) {
                checkpointRows(
                    checkpoints = uiState.checkpoints,
                    samples = uiState.samples,
                    jobs = uiState.generatedJobs,
                    pinned = pinnedPaths,
                )
            }
            val allCheckpoints = remember(uiState.checkpoints, rawCheckpointCards) {
                (uiState.checkpoints + rawCheckpointCards.mapNotNull { it.checkpoint }).distinctBy { it.path }
            }
            val leaderboard = remember(allCheckpoints, uiState.blindTestState) {
                if (uiState.blindTestState != null && allCheckpoints.isNotEmpty()) {
                    computeLeaderboard(allCheckpoints, uiState.blindTestState)
                } else {
                    emptyList()
                }
            }
            val checkpointCards = remember(rawCheckpointCards, leaderboard, uiState.checkpointSortMode) {
                val attached = attachBlindTestLeaderboard(rawCheckpointCards, leaderboard)
                if (uiState.checkpointSortMode == CheckpointSortMode.BLIND_TEST) {
                    sortCheckpointRowsByBlindTest(attached)
                } else {
                    attached
                }
            }
            LazyColumn(
                state = listState,
                modifier = Modifier.fillMaxSize().padding(horizontal = 20.dp, vertical = 16.dp),
                verticalArrangement = Arrangement.spacedBy(16.dp)
            ) {
                item {
                    // The bar is the list's own first row: scrolling takes it away and brings it
                    // back with everything else, and the list's scroll position is the only one
                    // there is.
                    DashboardHeader(uiState = uiState, viewModel = viewModel)
                    HorizontalDivider(color = rankoColors.stroke.copy(alpha = 0.55f))
                }
                item {
                    DashboardSectionHeader("Training Control")
                    Spacer(Modifier.height(4.dp))
                    TrainControlCard(
                        iconOnly = portrait,
                        portrait = portrait,
                        status = uiState.trainStatus,
                        commandInFlight = uiState.commandInFlight,
                        controlsEnabled = trainingControlsEnabled(uiState),
                        pendingCommand = uiState.pendingCommand,
                        settingsEnabled = liveSettingsEnabled(uiState),
                        settingsInFlight = uiState.settingsInFlight,
                        settingsError = uiState.settingsError,
                        // With no live run the row describes what Start would use.
                        configSaveEveryNSteps = uiState.config.int("save_every_n_steps"),
                        configSamplingEnabled = uiState.config.flag("sampling_enabled"),
                        onApplySettings = viewModel::applyTrainSettings,
                        shownRun = displayedRun(uiState.runs, uiState.selectedRun, uiState.runId),
                        outputDir = uiState.config.string("output_dir"),
                        loggingDir = uiState.config.string("logging_dir"),
                        resumeFrom = uiState.config.string("resume_lora_path"),
                        onStart = viewModel::startTraining,
                        onPause = viewModel::pauseTraining,
                        onResume = viewModel::resumeTraining,
                        onStop = viewModel::stopTraining,
                        onReset = viewModel::resetTraining,
                    )
                }

                item {
                    DashboardSectionHeader("Hardware")
                    Spacer(Modifier.height(4.dp))
                    HardwareSection(uiState, portrait = portrait)
                }

                item {
                    PathRow(uiState.config, uiState.runId, portrait = portrait)
                }

                item {
                    DashboardSectionHeader("Real-time Metrics")
                    Spacer(Modifier.height(4.dp))
                    MetricsSection(uiState, portrait = portrait)
                }

                item {
                    DashboardSectionHeader("Training Charts")
                    Spacer(Modifier.height(4.dp))
                    val chartRun = displayedRun(uiState.runs, uiState.selectedRun, uiState.runId)
                    LaunchedEffect(chartRun?.runId) { viewModel.loadChartView() }
                    ChartsSection(
                        uiState = uiState,
                        onPickStep = viewModel::pickCheckpointAt,
                        onStepSpan = viewModel::setStepSpan,
                        onOutlierClip = viewModel::setOutlierClip,
                        onSmoothExtra = viewModel::setSmoothExtraDp,
                        onSmoothing = viewModel::setSmoothing,
                        onChartStroke = viewModel::setChartStroke,
                        onChartViewFinished = viewModel::saveChartView,
                        onResetChartView = viewModel::resetChartView,
                        onResizeTopHeight = viewModel::resizeChartHeightTop,
                        onResizeSideHeight = viewModel::resizeChartHeightSide,
                        chartInteractions = viewModel.chartInteractions,
                    )
                }

                item {
                    DashboardSectionHeader("Sampling Prompts")
                    Spacer(Modifier.height(4.dp))
                    // Read once per run rather than on every poll: only an edit changes it.
                    val promptRun = displayedRun(uiState.runs, uiState.selectedRun, uiState.runId)
                    LaunchedEffect(promptRun?.runId) { viewModel.loadSamplePrompts() }
                    SamplingPromptsSection(
                        prompts = uiState.samplePrompts,
                        loading = uiState.samplePromptsLoading,
                        error = uiState.samplePromptsError,
                        saving = uiState.samplePromptsSaving,
                        onEdit = viewModel::openSamplePromptsEditor,
                        onReset = viewModel::resetSamplePrompts,
                    )
                }

                item {
                    if (portrait) {
                        Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                            DashboardSectionHeader("Checkpoints")
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                            ) {
                                Text(
                                    text = "Sort:",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = rankoColors.textDim,
                                )
                                CapsuleButton(
                                    text = "Step",
                                    onClick = { viewModel.setCheckpointSortMode(CheckpointSortMode.DEFAULT) },
                                    emphasized = uiState.checkpointSortMode == CheckpointSortMode.DEFAULT,
                                    compact = true,
                                )
                                CapsuleButton(
                                    text = "🏆 Blind Test",
                                    onClick = { viewModel.setCheckpointSortMode(CheckpointSortMode.BLIND_TEST) },
                                    emphasized = uiState.checkpointSortMode == CheckpointSortMode.BLIND_TEST,
                                    compact = true,
                                )
                            }
                        }
                    } else {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            DashboardSectionHeader("Checkpoints")
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                            ) {
                                Text(
                                    text = "Sort:",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = rankoColors.textDim,
                                )
                                CapsuleButton(
                                    text = "Step",
                                    onClick = { viewModel.setCheckpointSortMode(CheckpointSortMode.DEFAULT) },
                                    emphasized = uiState.checkpointSortMode == CheckpointSortMode.DEFAULT,
                                    compact = true,
                                )
                                CapsuleButton(
                                    text = "🏆 Blind Test",
                                    onClick = { viewModel.setCheckpointSortMode(CheckpointSortMode.BLIND_TEST) },
                                    emphasized = uiState.checkpointSortMode == CheckpointSortMode.BLIND_TEST,
                                    compact = true,
                                )
                            }
                        }
                    }
                    Spacer(Modifier.height(4.dp))
                    // The thumbnail edge this section's cards draw at; released and stored with the
                    // rest of the run's chart view (`sample_thumb_dp`).
                    HeaderSlider(
                        label = "Sample Size: ${uiState.sampleThumbSize.roundToInt()} dp",
                        value = uiState.sampleThumbSize,
                        range = 80f..360f,
                        onChange = viewModel::setSampleThumbSize,
                        onChangeFinished = viewModel::saveChartView,
                        modifier = Modifier.widthIn(max = 340.dp),
                    )
                }

                // A generation of its own keeps the card busy, so the buttons follow both rules.
                val runningBatchJob = runningBatch(uiState.generatedJobs)
                val gpuFree = generationAllowed(uiState.trainStatus) && runningJob(uiState.generatedJobs) == null
                val showSetBadges = showsSampleSetBadges(uiState.samples)
                val regeneratingSamplePaths =
                    regeneratingPaths(uiState.generatedJobs, uiState.regenerateLoadingPath)

                item {
                    val unpinnedCount = checkpointCards.count { it.checkpoint != null && !it.pinned }
                    var confirmClearUnpinned by remember { mutableStateOf(false) }
                    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(10.dp),
                        ) {
                            CapsuleButton(
                                text = if (uiState.clearingUnpinned) {
                                    "Clearing weights…"
                                } else {
                                    "Clear unpinned weights"
                                },
                                onClick = { confirmClearUnpinned = true },
                                enabled = unpinnedCount >= 1 && !uiState.clearingUnpinned && gpuFree,
                                danger = true,
                                compact = true,
                            )
                            Text(
                                text = if (unpinnedCount == 1) {
                                    "1 unpinned checkpoint"
                                } else {
                                    "$unpinnedCount unpinned checkpoints"
                                },
                                style = MaterialTheme.typography.labelSmall,
                                color = rankoColors.textDim,
                            )
                        }
                        uiState.unpinnedClearResult?.let { result ->
                            Text(
                                text = unpinnedClearLabel(result),
                                style = MaterialTheme.typography.bodySmall,
                                color = if (result.error != null || result.errors.isNotEmpty()) {
                                    rankoColors.qualityRed
                                } else {
                                    rankoColors.textDim
                                },
                            )
                        }
                    }
                    if (confirmClearUnpinned) {
                        AlertDialog(
                            onDismissRequest = { confirmClearUnpinned = false },
                            title = { Text("Clear unpinned weights") },
                            text = {
                                Text(
                                    "Delete $unpinnedCount unpinned checkpoint " +
                                        (if (unpinnedCount == 1) "directory" else "directories") +
                                        "? Sample images, pinned checkpoints, logs and other runs are kept.",
                                )
                            },
                            confirmButton = {
                                TextButton(
                                    onClick = {
                                        confirmClearUnpinned = false
                                        viewModel.clearUnpinnedWeights()
                                    },
                                ) { Text("Delete") }
                            },
                            dismissButton = {
                                TextButton(onClick = { confirmClearUnpinned = false }) { Text("Cancel") }
                            },
                        )
                    }
                }

                item {
                    SampleRangeRow(
                        rows = checkpointCards,
                        batch = runningBatchJob,
                        starting = uiState.isStartingBatch,
                        canStart = gpuFree,
                        note = uiState.batchError ?: uiState.generatedError,
                        onSampleRange = { from, to ->
                            viewModel.openSamplePass(
                                SamplePassRequest(
                                    kind = SamplePassKind.SAMPLE_RANGE,
                                    detail = samplePassDetail(
                                        SamplePassKind.SAMPLE_RANGE,
                                        checkpointsInRange(checkpointCards, from, to).size,
                                        fromStep = from,
                                        toStep = to,
                                    ),
                                    fromStep = from,
                                    toStep = to,
                                )
                            )
                        },
                        onCancel = { id -> viewModel.cancelGeneration(id) },
                        portrait = portrait,
                    )
                    val pinnedCount = checkpointCards.count { it.pinned }
                    if (pinnedCount > 0) {
                        PinnedSampleRow(
                            pinnedCount = pinnedCount,
                            starting = uiState.isStartingPinnedBatch,
                            canStart = gpuFree && runningBatchJob == null,
                            roundIndex = uiState.pinnedRoundIndex,
                            roundTotal = uiState.pinnedRoundsTotal,
                            onGeneratePinned = { rounds ->
                                viewModel.openSamplePass(
                                    SamplePassRequest(
                                        kind = SamplePassKind.PINNED,
                                        detail = samplePassDetail(
                                            SamplePassKind.PINNED,
                                            pinnedCount,
                                            rounds = rounds,
                                        ),
                                        rounds = rounds,
                                    )
                                )
                            },
                            onOpenBlindTest = viewModel::openBlindTest,
                        )
                    }
                }

                if (checkpointCards.any { it.pinned }) {
                    item { PinnedHintLine(uiState.checkpointPinsFile) }
                }
                uiState.pinsError?.let { message -> item { PinsErrorLine(message) } }

                if (checkpointCards.isEmpty()) {
                    item { CheckpointsEmptyCard() }
                } else {
                    // One lazy item per checkpoint: a finished run can hold dozens, and each
                    // card asks for its own thumbnails. The pinned cards are the section's
                    // prefix, so the divider between the two groups is one item too.
                    val pinnedCards = checkpointCards.filter { it.pinned }
                    val restCards = checkpointCards.filterNot { it.pinned }
                    val card: @Composable (CheckpointRow) -> Unit = { row ->
                        val cardKey = checkpointRowKey(row)
                        CheckpointRowCard(
                            portrait = portrait,
                            row = row,
                            samplesExpanded = cardKey in uiState.expandedSampleCards,
                            onToggleSamplesExpanded = { viewModel.toggleSampleCardExpanded(cardKey) },
                            spark = avgLossSpark,
                            valSpark = valAvgLossSpark,
                            saveEveryNSteps = uiState.runSaveEveryNSteps,
                            thumbSize = uiState.sampleThumbSize,
                            showSetBadges = showSetBadges,
                            newJobIds = uiState.sessionJobIds,
                            gpuFree = gpuFree,
                            starting = uiState.isGeneratingCheckpoint == row.checkpoint?.path,
                            busyElsewhere = uiState.isGeneratingCheckpoint != null &&
                                uiState.isGeneratingCheckpoint != row.checkpoint?.path,
                            startingEvaluation = uiState.isStartingEvaluation == row.checkpoint?.path,
                            pinning = uiState.pinningPath == row.checkpoint?.path,
                            pinEnabled = uiState.pinningPath == null,
                            exportInFlightPath = uiState.exportInFlightPath,
                            exportResult = uiState.exportResult,
                            sendInFlightPath = uiState.sendInFlightPath,
                            sendResult = uiState.sendResult,
                            clearingSamples = uiState.clearingSamplesPath != null,
                            clearSamplesResult = uiState.clearSamplesResult
                                ?.takeIf { it.path == row.checkpoint?.path },
                            sampleRevisions = uiState.sampleRevisions,
                            regeneratingPaths = regeneratingSamplePaths,
                            regenerateError = uiState.regenerateError
                                ?.takeIf { it.checkpointPath == row.checkpoint?.path },
                            onRegenerate = viewModel::planRegenerateSample,
                            onOpen = { viewModel.openPreview(it) },
                            onGenerate = { checkpoint ->
                                viewModel.openSamplePass(
                                    SamplePassRequest(
                                        kind = SamplePassKind.CHECKPOINT_SAMPLES,
                                        detail = samplePassDetail(
                                            SamplePassKind.CHECKPOINT_SAMPLES,
                                            uiState.samplePrompts?.sets?.size ?: 0,
                                        ),
                                        checkpoint = checkpoint,
                                    )
                                )
                            },
                            onEvaluate = { checkpoint, images, jobId ->
                                viewModel.openEvaluation(checkpoint, images, jobId)
                            },
                            onCancelEvaluation = { id -> viewModel.cancelGeneration(id) },
                            onOpenEvaluation = viewModel::showEvaluation,
                            onTogglePin = viewModel::toggleCheckpointPin,
                            onSaveAs = viewModel::saveCheckpointAs,
                            onSendToAutomation = { cp ->
                                viewModel.sendCheckpointToAutomation(cp) { send ->
                                    onSendToAutomation(send)
                                }
                            },
                            onClearSamples = viewModel::clearCheckpointSamples,
                        )
                    }
                    if (uiState.checkpointSortMode == CheckpointSortMode.BLIND_TEST) {
                        items(checkpointCards, key = { checkpointRowKey(it) }) { row -> card(row) }
                    } else {
                        items(pinnedCards, key = { checkpointRowKey(it) }) { row -> card(row) }
                        if (pinnedCards.isNotEmpty() && restCards.isNotEmpty()) {
                            item {
                                CheckpointsDivider(
                                    pinned = pinnedCards.size,
                                    rest = restCards.size,
                                )
                            }
                        }
                        items(restCards, key = { checkpointRowKey(it) }) { row -> card(row) }
                    }
                }

                item { Spacer(Modifier.height(24.dp)) }
            }

            VerticalScrollbar(
                modifier = Modifier
                    .align(Alignment.CenterEnd)
                    .fillMaxHeight()
                    .padding(vertical = 8.dp),
                adapter = rememberScrollbarAdapter(listState)
            )
        }

        if (uiState.isLoading) {
            LinearProgressIndicator(
                modifier = Modifier.fillMaxWidth().align(Alignment.TopCenter)
            )
        }

        if (uiState.samplePromptsEditorOpen) {
            val prompts = uiState.samplePrompts
            if (prompts != null && prompts.reason.isBlank() && prompts.sets.isNotEmpty()) {
                BoxWithConstraints(modifier = Modifier.fillMaxSize()) {
                    SamplePromptsEditorDialog(
                        prompts = prompts,
                        saving = uiState.samplePromptsSaving,
                        error = uiState.samplePromptsError,
                        maxWidth = maxWidth - PAGE_PANEL_MARGIN,
                        maxHeight = maxHeight - PAGE_PANEL_MARGIN,
                        onSave = viewModel::saveSamplePrompts,
                        onDismiss = viewModel::closeSamplePromptsEditor,
                    )
                }
            }
        }

        uiState.regenerateConfirm?.let { confirm ->
            RegenerateConfirmDialog(
                confirm = confirm,
                onConfirm = viewModel::confirmRegenerate,
                onDismiss = viewModel::cancelRegenerate,
            )
        }

        uiState.evaluationTarget?.let { target ->
            // The panel is a dialog, so it cannot inherit this page's constraints: it is told how
            // much room the window has and scrolls inside that (`PAGE_PANEL_MARGIN` on each side).
            BoxWithConstraints(modifier = Modifier.fillMaxSize()) {
                EvaluationDialog(
                    target = target,
                    job = uiState.generatedJobs.firstOrNull { it.id == target.jobId },
                    tagger = uiState.taggerInfo,
                    prompts = uiState.evaluationPrompts,
                    promptsLoading = uiState.evaluationPromptsLoading,
                    promptsError = uiState.evaluationPromptsError,
                    selectedTags = uiState.evaluationTagSelection,
                    starting = uiState.isStartingEvaluation == target.checkpoint.path,
                    error = uiState.evaluationError,
                    detailsOpen = uiState.evaluationDetailsOpen,
                    backendChoice = uiState.sampleBackendChoice,
                    comfyCheckpoints = uiState.comfyCheckpoints,
                    comfyCheckpointsLoading = uiState.comfyCheckpointsLoading,
                    comfyCheckpointsError = uiState.comfyCheckpointsError,
                    onBackendChoice = viewModel::setSampleBackendChoice,
                    onRefreshCheckpoints = viewModel::refreshComfyCheckpoints,
                    maxWidth = maxWidth - PAGE_PANEL_MARGIN,
                    maxHeight = maxHeight - PAGE_PANEL_MARGIN,
                    onToggleTag = viewModel::toggleEvaluationTag,
                    onClearTags = viewModel::clearEvaluationTags,
                    onToggleDetails = viewModel::toggleEvaluationDetails,
                    onCancel = { id -> viewModel.cancelGeneration(id) },
                    onStart = { depth, threshold, categories, tags, backend ->
                        viewModel.startEvaluation(depth, threshold, categories, tags, backend)
                    },
                    onDismiss = viewModel::dismissEvaluation,
                )
            }
        }

        uiState.samplePassRequest?.let { request ->
            // Like the evaluation panel, a dialog cannot inherit this page's constraints.
            BoxWithConstraints(modifier = Modifier.fillMaxSize()) {
                SampleBackendDialog(
                    request = request,
                    choice = uiState.sampleBackendChoice,
                    checkpoints = uiState.comfyCheckpoints,
                    checkpointsLoading = uiState.comfyCheckpointsLoading,
                    checkpointsError = uiState.comfyCheckpointsError,
                    // One entry at a time, and only one of these is ever open.
                    starting = uiState.isStartingBatch ||
                        uiState.isStartingPinnedBatch ||
                        uiState.isGeneratingCheckpoint != null,
                    error = uiState.batchError ?: uiState.generatedError,
                    onChoiceChange = viewModel::setSampleBackendChoice,
                    onRefreshCheckpoints = viewModel::refreshComfyCheckpoints,
                    onConfirm = viewModel::confirmSamplePass,
                    onDismiss = viewModel::closeSamplePass,
                    maxWidth = maxWidth - PAGE_PANEL_MARGIN,
                )
            }
        }

        if (uiState.blindTestOpen) {
            val pinnedPaths = uiState.checkpointPins.map { it.path }.toSet()
            val pinnedCheckpoints = uiState.checkpoints.filter { it.path in pinnedPaths }
            BlindTestDialog(
                pinnedCheckpoints = pinnedCheckpoints,
                jobs = uiState.generatedJobs,
                state = uiState.blindTestState,
                loading = uiState.blindTestLoading,
                error = uiState.blindTestError,
                onChoice = { leftCp, rightCp, chosen, profileIndex, isCanary ->
                    viewModel.recordBlindTestChoice(
                        leftCheckpoint = leftCp,
                        rightCheckpoint = rightCp,
                        chosen = chosen,
                        profileIndex = profileIndex,
                        isCanary = isCanary,
                    )
                },
                onReset = viewModel::resetBlindTest,
                onDismiss = viewModel::closeBlindTest,
            )
        }

        uiState.chartPick?.let { pick ->
            CheckpointPanelOverlay(
                pick = pick,
                metrics = uiState.metrics,
                samples = uiState.samples,
                generatedJobs = uiState.generatedJobs,
                generatedError = uiState.generatedError,
                originInRoot = dashboardOrigin,
                userSize = uiState.chartPanelSize,
                previewOpen = uiState.previewIndex != null,
                // One rule for "may a generation start", shared with the Checkpoints section and
                // mirroring api.py's `_gpu_busy`: a paused run is fine, it has given the card back.
                gpuFree = generationAllowed(uiState.trainStatus),
                newJobIds = uiState.sessionJobIds,
                exportInFlightPath = uiState.exportInFlightPath,
                exportResult = uiState.exportResult,
                pinned = pick.checkpoint != null &&
                    uiState.checkpointPins.any { it.path == pick.checkpoint.path },
                pinning = uiState.pinningPath == pick.checkpoint?.path,
                pinEnabled = uiState.pinningPath == null,
                pinsError = uiState.pinsError,
                onResize = viewModel::setChartPanelSize,
                sampleRevisions = uiState.sampleRevisions,
                regeneratingPaths = regeneratingPaths(uiState.generatedJobs, uiState.regenerateLoadingPath),
                onRegenerate = viewModel::planRegenerateSample,
                onOpenSample = { viewModel.openPreview(it) },
                onSaveAs = viewModel::saveCheckpointAs,
                onTogglePin = viewModel::toggleCheckpointPin,
                onToggleForm = viewModel::toggleGenerateForm,
                onUpdateForm = viewModel::updateChartPickForm,
                onGenerate = { rowStep -> viewModel.generateSample(rowStep) },
                onClose = viewModel::dismissChartPick,
            )
        }

        val previewIndex = uiState.previewIndex
        if (previewIndex != null) {
            // The section's own list, so a thumbnail the page drew always resolves to an index.
            val previewImages = previewList(uiState.checkpoints, uiState.samples, uiState.generatedJobs)
            if (previewImages.isNotEmpty()) {
                SamplePreviewOverlay(
                    samples = previewImages,
                    index = previewIndex.coerceIn(previewImages.indices),
                    revisions = uiState.sampleRevisions,
                    onClose = viewModel::closePreview,
                    onPrev = viewModel::previewPrev,
                    onNext = viewModel::previewNext,
                    portrait = portrait,
                )
            }
        }
    }
}

@Composable
private fun DashboardHeader(
    uiState: DashboardUiState,
    viewModel: DashboardScreenViewModel,
) {
    Column(
        // The list the bar heads already carries the page's margins.
        modifier = Modifier
            .fillMaxWidth()
            .padding(bottom = 12.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Column(modifier = Modifier.weight(1f).padding(end = 16.dp)) {
                Text(
                    text = "Dashboard",
                    style = MaterialTheme.typography.titleLarge,
                    fontWeight = FontWeight.Bold,
                    maxLines = 1,
                    softWrap = false,
                    overflow = TextOverflow.Ellipsis,
                )
                Text(
                    text = if (uiState.connected) "Helper connected" else "Helper disconnected",
                    style = MaterialTheme.typography.bodySmall,
                    color = if (uiState.connected) rankoColors.accentPink
                    else rankoColors.qualityRed,
                    maxLines = 1,
                    softWrap = false,
                    overflow = TextOverflow.Ellipsis,
                )
            }

            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(16.dp)
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Text(
                        text = if (uiState.autoRefresh) "3s ON" else "OFF",
                        style = MaterialTheme.typography.labelLarge,
                        color = if (uiState.autoRefresh) rankoColors.accentPink
                        else rankoColors.textDim,
                        maxLines = 1,
                        softWrap = false,
                    )
                    Switch(
                        checked = uiState.autoRefresh,
                        onCheckedChange = { viewModel.toggleAutoRefresh(it) }
                    )
                }
                CapsuleButton(
                    text = "Refresh",
                    onClick = { viewModel.refreshNow() },
                    compact = true,
                    emphasized = true,
                ) {
                    Icon(Icons.Default.Refresh, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("Refresh", fontWeight = FontWeight.SemiBold)
                }
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            RunSelector(
                runs = uiState.runs,
                selected = uiState.selectedRun,
                resolvedRunId = uiState.runId,
                onSelect = viewModel::selectRun,
                modifier = Modifier.weight(1f),
            )
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            CompactMetric("Dataset", uiState.config.string("train_data_dir"))
            CompactMetric("Target", uiState.config.string("output_name"))
            CompactMetric("Base Model", uiState.config.string("pretrained_model_name_or_path"))
        }

        uiState.errorMessage?.let { message ->
            PorcelainCard {
                Text(
                    text = message,
                    color = rankoColors.qualityRed,
                    style = MaterialTheme.typography.bodySmall
                )
            }
        }
    }
}

@Composable
internal fun PathRow(config: JsonObject, runId: String?, portrait: Boolean = false) {
    val loggingDir = config.string("logging_dir")
    val outputDir = config.string("output_dir")
    val run = runId?.takeIf { it.isNotBlank() }
    val chips = listOf(
        "Run" to (run ?: "—"),
        "Logs" to (run?.let { "$loggingDir/$it" } ?: "—"),
        "Output" to (run?.let { "$outputDir/$it" } ?: "—"),
    )
    if (portrait) {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
            chips.forEach { (label, path) -> PathChip(label, path, expand = true) }
        }
    } else {
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            chips.forEach { (label, path) -> PathChip(label, path) }
        }
    }
}

@Composable
internal fun MetricsSection(uiState: DashboardUiState, portrait: Boolean) {
    val stats = uiState.latestStats
    if (stats.isEmpty()) {
        PorcelainCard {
            Text(
                "No TensorBoard logs found yet. Waiting for training to start...",
                style = MaterialTheme.typography.bodyMedium,
                color = rankoColors.textDim,
            )
        }
        return
    }

    val currentStep = stats["current_step"]?.jsonPrimitive?.intOrNull?.toString() ?: "-"
    val latestLoss = stats["Train/Loss"]?.jsonPrimitive?.floatOrNull?.let { formatFourDecimals(it) } ?: "-"
    val unetLr = stats["UNet/LR/Effective_Actual_LR"]?.jsonPrimitive?.floatOrNull
        ?.let { formatScientificTwoDecimals(it) } ?: "-"
    val teLr = stats["TE/LR/Effective_Actual_LR"]?.jsonPrimitive?.floatOrNull
        ?.let { formatScientificTwoDecimals(it) } ?: "-"

    val colors = rankoColors
    if (portrait) {
        Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Row(horizontalArrangement = Arrangement.spacedBy(12.dp), modifier = Modifier.fillMaxWidth()) {
                MetricCard("Current Step", currentStep, colors.accentPink, Modifier.weight(1f))
                MetricCard("Latest Loss", latestLoss, colors.qualityRed, Modifier.weight(1f))
            }
            Row(horizontalArrangement = Arrangement.spacedBy(12.dp), modifier = Modifier.fillMaxWidth()) {
                MetricCard("UNet LR", unetLr, colors.accentBlue, Modifier.weight(1f))
                MetricCard("TE Effective LR", teLr, colors.accentLilac, Modifier.weight(1f))
            }
        }
    } else {
        Row(horizontalArrangement = Arrangement.spacedBy(12.dp), modifier = Modifier.fillMaxWidth()) {
            MetricCard("Current Step", currentStep, colors.accentPink, Modifier.weight(1f))
            MetricCard("Latest Loss", latestLoss, colors.qualityRed, Modifier.weight(1f))
            MetricCard("UNet LR", unetLr, colors.accentBlue, Modifier.weight(1f))
            MetricCard("TE Effective LR", teLr, colors.accentLilac, Modifier.weight(1f))
        }
    }
}

@Composable
private fun ChartsSection(
    uiState: DashboardUiState,
    chartInteractions: StepChartInteractionStore,
    onPickStep: (Float, Offset) -> Unit,
    onStepSpan: (Float) -> Unit,
    onOutlierClip: (Float) -> Unit,
    onSmoothExtra: (Float) -> Unit,
    onSmoothing: (Float) -> Unit,
    onChartStroke: (Float) -> Unit,
    onChartViewFinished: () -> Unit,
    onResetChartView: () -> Unit,
    onResizeTopHeight: (Float) -> Unit,
    onResizeSideHeight: (Float) -> Unit,
) {
    val metrics = uiState.metrics
    val smoothing = uiState.smoothing
    val stroke = uiState.chartStroke
    val colors = rankoColors
    val pickMarkers = uiState.chartPick?.let {
        ChartPickMarkers(clickedStep = it.step, matchedStep = it.checkpoint?.step)
    }
    val pinnedSteps = remember(uiState.checkpointPins) { pinnedMarkerSteps(uiState.checkpointPins) }
    val pickSnapSteps = remember(uiState.checkpoints) {
        uiState.checkpoints.mapNotNull { it.step }.distinct().sorted()
    }
    val avgPoints = metrics["Train/Avg_Loss"].orEmpty()
    val valAvgPoints = metrics["Val/Avg_Loss"].orEmpty()
    val valFixedPoints = metrics["Val/Fixed_Loss"].orEmpty()
    val epochMarks = epochBoundaries(
        uiState.stepsPerEpoch,
        maxOf(
            avgPoints.maxOfOrNull { it.step } ?: 0,
            valAvgPoints.maxOfOrNull { it.step } ?: 0,
            valFixedPoints.maxOfOrNull { it.step } ?: 0,
        ).toFloat(),
    )
    BoxWithConstraints(modifier = Modifier.fillMaxWidth()) {
        val isWide = maxWidth > 720.dp
        Column(verticalArrangement = Arrangement.spacedBy(12.dp), modifier = Modifier.fillMaxWidth()) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(16.dp),
            ) {
                HeaderSlider(
                    label = "Steps: ${uiState.stepSpan.roundToInt()}",
                    value = uiState.stepSpan,
                    range = 100f..8000f,
                    onChange = onStepSpan,
                    onChangeFinished = onChartViewFinished,
                    modifier = Modifier.weight(1f),
                )
                HeaderSlider(
                    label = "Y clip: ${(uiState.outlierClip * 100).roundToInt()}%",
                    value = uiState.outlierClip,
                    range = 0f..0.40f,
                    onChange = onOutlierClip,
                    onChangeFinished = onChartViewFinished,
                    modifier = Modifier.weight(1f),
                )
                HeaderSlider(
                    label = "Smooth +: ${smoothExtraLabel(uiState.smoothExtraDp)} dp",
                    value = uiState.smoothExtraDp,
                    range = 0f..6f,
                    onChange = onSmoothExtra,
                    onChangeFinished = onChartViewFinished,
                    modifier = Modifier.weight(1f),
                )
            }
            // Curve smoothing and line thickness belong to the charts they change, not the page
            // header; unlike the three above, they are session-only.
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(16.dp),
            ) {
                HeaderSlider(
                    label = "Curve Smoothing: ${((uiState.smoothing * 100).roundToInt() / 100.0)}",
                    value = uiState.smoothing,
                    range = 0f..0.99f,
                    onChange = onSmoothing,
                    modifier = Modifier.weight(1f),
                )
                HeaderSlider(
                    label = "Chart Line: ${((uiState.chartStroke * 10).roundToInt() / 10.0)}",
                    value = uiState.chartStroke,
                    range = 1f..8f,
                    onChange = onChartStroke,
                    modifier = Modifier.weight(1f),
                )
            }
            if (chartInteractions.state.detached) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text(
                        text = "Detach · viewport held",
                        color = colors.accentPink,
                        style = MaterialTheme.typography.labelMedium,
                    )
                    Spacer(modifier = Modifier.weight(1f))
                    CapsuleButton(
                        text = "Reset",
                        onClick = onResetChartView,
                        compact = true,
                        emphasized = true,
                    )
                }
            }
            uiState.chartViewError?.let { message ->
                Text(
                    text = message,
                    color = colors.qualityRed,
                    style = MaterialTheme.typography.bodySmall,
                )
            }
            MultiSeriesChartCard(
                title = "Train / Avg Loss",
                // A run with the validation feature off (or before its first cadence step) logs
                // neither validation tag, so the card falls back to the single training curve
                // instead of showing two empty legend entries.
                series = listOfNotNull(
                    ChartSeries("Avg Loss", avgPoints, colors.accentPink),
                    ChartSeries("Val Avg Loss", valAvgPoints, colors.accentBlue)
                        .takeIf { valAvgPoints.isNotEmpty() },
                    ChartSeries("Val Fixed Loss", valFixedPoints, colors.accentRose)
                        .takeIf { valFixedPoints.isNotEmpty() },
                ),
                smoothing = smoothing,
                modifier = Modifier.fillMaxWidth(),
                outlierClip = uiState.outlierClip,
                strokeWidth = stroke,
                chartHeight = uiState.chartHeightTop,
                showLegend = true,
                defaultStepSpan = uiState.stepSpan,
                onPickStep = onPickStep,
                showHoverStep = true,
                pickMarkers = pickMarkers,
                epochMarks = epochMarks,
                pinnedSteps = pinnedSteps,
                pickSnapSteps = pickSnapSteps,
                smoothExtraDp = uiState.smoothExtraDp,
                chartId = STEP_CHART_AVG_LOSS,
                interaction = chartInteractions,
                onResizeHeight = onResizeTopHeight,
            )
            if (isWide) {
                Row(horizontalArrangement = Arrangement.spacedBy(12.dp), modifier = Modifier.fillMaxWidth()) {
                    TrainingChartCard(
                        "Train / Loss",
                        metrics["Train/Loss"].orEmpty(),
                        colors.qualityRed,
                        smoothing,
                        stroke,
                        uiState.stepSpan,
                        uiState.outlierClip,
                        uiState.smoothExtraDp,
                        Modifier.weight(1f),
                        STEP_CHART_TRAIN_LOSS,
                        chartInteractions,
                        pinnedSteps,
                        uiState.chartHeightSide,
                        onResizeSideHeight,
                    )
                    LearningRateChartCard(
                        metrics = metrics,
                        stepsPerEpoch = uiState.stepsPerEpoch,
                        outlierClip = uiState.outlierClip,
                        smoothing = smoothing,
                        stroke = stroke,
                        stepSpan = uiState.stepSpan,
                        smoothExtraDp = uiState.smoothExtraDp,
                        modifier = Modifier.weight(1f),
                        chartId = STEP_CHART_LEARNING_RATE,
                        interaction = chartInteractions,
                        pinnedSteps = pinnedSteps,
                        chartHeight = uiState.chartHeightSide,
                        onResizeHeight = onResizeSideHeight,
                    )
                }
            } else {
                TrainingChartCard(
                    "Train / Loss",
                    metrics["Train/Loss"].orEmpty(),
                    colors.qualityRed,
                    smoothing,
                    stroke,
                    uiState.stepSpan,
                    uiState.outlierClip,
                    uiState.smoothExtraDp,
                    Modifier.fillMaxWidth(),
                    STEP_CHART_TRAIN_LOSS,
                    chartInteractions,
                    pinnedSteps,
                    uiState.chartHeightSide,
                    onResizeSideHeight,
                )
                LearningRateChartCard(
                    metrics = metrics,
                    stepsPerEpoch = uiState.stepsPerEpoch,
                    outlierClip = uiState.outlierClip,
                    smoothing = smoothing,
                    stroke = stroke,
                    stepSpan = uiState.stepSpan,
                    smoothExtraDp = uiState.smoothExtraDp,
                    modifier = Modifier.fillMaxWidth(),
                    chartId = STEP_CHART_LEARNING_RATE,
                    interaction = chartInteractions,
                    pinnedSteps = pinnedSteps,
                    chartHeight = uiState.chartHeightSide,
                    onResizeHeight = onResizeSideHeight,
                )
            }
        }
    }
}

/** Training chart with the always-on hover step readout. */
@Composable
private fun TrainingChartCard(
    title: String,
    points: List<MetricPoint>,
    color: Color,
    smoothing: Float,
    stroke: Float,
    stepSpan: Float,
    outlierClip: Float,
    smoothExtraDp: Float,
    modifier: Modifier,
    chartId: String,
    interaction: StepChartInteractionStore,
    pinnedSteps: List<Int>,
    chartHeight: Dp,
    onResizeHeight: (Float) -> Unit,
) {
    ChartCard(
        title = title,
        points = points,
        color = color,
        smoothing = smoothing,
        modifier = modifier,
        outlierClip = outlierClip,
        strokeWidth = stroke,
        defaultStepSpan = stepSpan,
        showHoverStep = true,
        smoothExtraDp = smoothExtraDp,
        chartId = chartId,
        interaction = interaction,
        pinnedSteps = pinnedSteps,
        chartHeight = chartHeight,
        onResizeHeight = onResizeHeight,
    )
}

/**
 * The two learning rates, each on its own axis, plus the emerald stability curve: the rolling
 * population variance of the raw `Val/Fixed_Loss` series over a `± steps_per_epoch / 4` window,
 * which turns "the held-out loss is settling" into a curve that flattens as it does. The variance
 * needs a known epoch length and at least two of its own points; without either the card is the two
 * learning-rate curves it always was.
 */
@Composable
private fun LearningRateChartCard(
    metrics: Map<String, List<MetricPoint>>,
    stepsPerEpoch: Int?,
    outlierClip: Float,
    smoothing: Float,
    stroke: Float,
    stepSpan: Float,
    smoothExtraDp: Float,
    modifier: Modifier,
    chartId: String,
    interaction: StepChartInteractionStore,
    pinnedSteps: List<Int>,
    chartHeight: Dp,
    onResizeHeight: (Float) -> Unit,
) {
    val colors = rankoColors
    val variance = rollingPopulationVariance(metrics["Val/Fixed_Loss"].orEmpty(), stepsPerEpoch)
    MultiSeriesChartCard(
        title = "Learning Rate",
        series = listOfNotNull(
            ChartSeries("UNet LR", metrics["UNet/LR/Effective_Actual_LR"].orEmpty(), colors.accentBlue),
            ChartSeries("TE LR", metrics["TE/LR/Effective_Actual_LR"].orEmpty(), colors.accentLilac),
            ChartSeries("Val Fixed Var", variance, ChartVarianceLine)
                .takeIf { variance.size >= 2 },
        ),
        smoothing = smoothing,
        modifier = modifier,
        outlierClip = outlierClip,
        strokeWidth = stroke,
        defaultStepSpan = stepSpan,
        smoothExtraDp = smoothExtraDp,
        axisCount = 3,
        showHoverStep = true,
        chartId = chartId,
        interaction = interaction,
        pinnedSteps = pinnedSteps,
        chartHeight = chartHeight,
        onResizeHeight = onResizeHeight,
    )
}

private fun smoothExtraLabel(dp: Float): String {
    val tenths = (dp * 10f).roundToInt().coerceAtLeast(0)
    return "${tenths / 10}.${tenths % 10}"
}

private fun unpinnedClearLabel(result: UnpinnedClearResult): String {
    result.error?.let { return it }
    val removed = result.removed.size
    val base = when (removed) {
        0 -> "No unpinned checkpoints removed"
        1 -> "Removed 1 unpinned checkpoint"
        else -> "Removed $removed unpinned checkpoints"
    }
    if (result.errors.isEmpty()) return base
    return "$base (${result.errors.size} failed)"
}

@Composable
private fun HeaderSlider(
    label: String,
    value: Float,
    range: ClosedFloatingPointRange<Float>,
    onChange: (Float) -> Unit,
    modifier: Modifier = Modifier,
    onChangeFinished: () -> Unit = {},
) {
    Column(modifier = modifier) {
        Text(
            text = label,
            style = MaterialTheme.typography.labelSmall,
            color = rankoColors.textDim
        )
        Slider(
            value = value,
            onValueChange = onChange,
            onValueChangeFinished = onChangeFinished,
            valueRange = range,
        )
    }
}

/**
 * Above the cards: the step range a batch would cover and the button that starts it, plus the
 * progress of the batch in flight with the button that stops it. The range is prefilled with the
 * run's own steps, so "all of them" is one click.
 */
@Composable
internal fun SampleRangeRow(
    rows: List<CheckpointRow>,
    batch: GeneratedSampleJob?,
    starting: Boolean,
    canStart: Boolean,
    note: String?,
    onSampleRange: (Int, Int) -> Unit,
    onCancel: (String) -> Unit,
    portrait: Boolean = false,
) {
    val colors = rankoColors
    val steps = checkpointSteps(rows)
    val defaultFrom = steps.firstOrNull()?.toString() ?: ""
    val defaultTo = steps.lastOrNull()?.toString() ?: ""
    var from by remember(defaultFrom) { mutableStateOf(defaultFrom) }
    var to by remember(defaultTo) { mutableStateOf(defaultTo) }
    val error = batchRangeError(rows, from, to)
    val fromStep = from.trim().toIntOrNull()
    val toStep = to.trim().toIntOrNull()

    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        batch?.let { running ->
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Text(
                    text = batchHeadline(running),
                    style = MaterialTheme.typography.bodySmall,
                    color = colors.accentPink,
                    modifier = Modifier.weight(1f),
                )
                CapsuleButton(
                    text = "Stop",
                    onClick = { onCancel(running.id) },
                    enabled = !running.cancelRequested,
                    compact = true,
                ) {
                    Text("Stop", fontWeight = FontWeight.SemiBold)
                }
            }
            if (running.totalImages > 0) {
                LinearProgressIndicator(
                    progress = {
                        running.imagesDone.toFloat().coerceAtMost(running.totalImages.toFloat()) /
                            running.totalImages
                    },
                    modifier = Modifier.fillMaxWidth().height(4.dp),
                )
            }
        }

        if (steps.isNotEmpty()) {
            val editable = canStart && batch == null
            val covered = if (fromStep != null && toStep != null) {
                checkpointsInRange(rows, fromStep, toStep).size
            } else {
                0
            }
            val fromField: @Composable () -> Unit = {
                OutlinedTextField(
                    value = from,
                    onValueChange = { text -> from = text.filter { it.isDigit() }.take(7) },
                    singleLine = true,
                    enabled = editable,
                    modifier = Modifier.width(96.dp),
                    label = { Text("from") },
                    textStyle = MaterialTheme.typography.bodySmall,
                    colors = rankoFieldColors(),
                    shape = rankoTokens.panel,
                )
            }
            val toField: @Composable () -> Unit = {
                OutlinedTextField(
                    value = to,
                    onValueChange = { text -> to = text.filter { it.isDigit() }.take(7) },
                    singleLine = true,
                    enabled = editable,
                    modifier = Modifier.width(96.dp),
                    label = { Text("to") },
                    textStyle = MaterialTheme.typography.bodySmall,
                    colors = rankoFieldColors(),
                    shape = rankoTokens.panel,
                )
            }
            val sampleButton: @Composable () -> Unit = {
                CapsuleButton(
                    text = if (starting) "Starting…" else "Sample range",
                    onClick = { if (fromStep != null && toStep != null) onSampleRange(fromStep, toStep) },
                    enabled = editable && !starting && error == null,
                    compact = true,
                ) {
                    Text(if (starting) "Starting…" else "Sample range", fontWeight = FontWeight.SemiBold)
                }
            }
            val coveredLabel: @Composable () -> Unit = {
                if (batch == null && covered > 0) {
                    Text(
                        text = "$covered checkpoint(s)",
                        style = MaterialTheme.typography.labelSmall,
                        color = colors.textDim,
                    )
                }
            }
            if (portrait) {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        Text(
                            text = "Sample range",
                            style = MaterialTheme.typography.bodySmall,
                            color = colors.textDim,
                        )
                        fromField()
                        toField()
                    }
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        sampleButton()
                        coveredLabel()
                    }
                }
            } else {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Text(
                        text = "Sample range",
                        style = MaterialTheme.typography.bodySmall,
                        color = colors.textDim,
                    )
                    fromField()
                    toField()
                    sampleButton()
                    coveredLabel()
                }
            }

            val reason = when {
                batch != null -> null
                !canStart -> "Pause the run, or stop it, to free the GPU"
                else -> error
            }
            reason?.let { message ->
                Text(
                    text = message,
                    style = MaterialTheme.typography.labelSmall,
                    color = colors.textDim,
                )
            }
        }

        note?.let { message -> GenerationErrorLine(message) }
    }
}

/**
 * The Checkpoints section's bulk action for its pinned cards: render the run's complete sample
 * sets for every valid pin in one detached batch, in the pin file's order. Shown once something is
 * pinned; enabled while the GPU is free and no other batch is going. The batch's progress and Stop
 * live in [SampleRangeRow] above, whose record is the same shape.
 */
@Composable
internal fun PinnedSampleRow(
    pinnedCount: Int,
    starting: Boolean,
    canStart: Boolean,
    /** 1-based round the VM is on and how many were asked for; 0/0 while nothing runs. */
    roundIndex: Int = 0,
    roundTotal: Int = 0,
    onGeneratePinned: (Int) -> Unit,
    onOpenBlindTest: (() -> Unit)? = null,
) {
    val colors = rankoColors
    // How many passes over the pins one click starts. The helper renders one pass per call, so the
    // VM starts them one after another; "1" keeps the button's old meaning.
    var rounds by remember { mutableStateOf("1") }
    val parsedRounds = rounds.trim().toIntOrNull()
    val roundsError = if (parsedRounds == null || parsedRounds !in 1..MAX_PINNED_ROUNDS) {
        "rounds must be 1–$MAX_PINNED_ROUNDS"
    } else {
        null
    }
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Row(
            // The row follows the sample-range block, whose own error line can sit right above it.
            modifier = Modifier.fillMaxWidth().padding(top = 8.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            CapsuleButton(
                text = if (starting) "Starting…" else "Generate pinned samples",
                onClick = { parsedRounds?.let(onGeneratePinned) },
                enabled = canStart && !starting && roundsError == null,
                compact = true,
            ) {
                Text(
                    if (starting) "Starting…" else "Generate pinned samples",
                    fontWeight = FontWeight.SemiBold,
                    maxLines = 1,
                    softWrap = false,
                )
            }
            OutlinedTextField(
                value = rounds,
                onValueChange = { text -> rounds = text.filter { it.isDigit() }.take(2) },
                singleLine = true,
                enabled = !starting,
                modifier = Modifier.width(80.dp),
                label = { Text("rounds") },
                textStyle = MaterialTheme.typography.bodySmall,
                colors = rankoFieldColors(),
                shape = rankoTokens.panel,
            )
            if (pinnedCount >= 2 && onOpenBlindTest != null) {
                CapsuleButton(
                    text = "Blind Test",
                    onClick = onOpenBlindTest,
                    compact = true,
                ) {
                    Text(
                        "Blind Test",
                        fontWeight = FontWeight.SemiBold,
                        maxLines = 1,
                        softWrap = false,
                    )
                }
            }
            Text(
                text = if (roundTotal > 1 && roundIndex > 0) {
                    "round $roundIndex/$roundTotal"
                } else if (pinnedCount == 1) {
                    "1 pinned checkpoint"
                } else {
                    "$pinnedCount pinned checkpoints"
                },
                style = MaterialTheme.typography.labelSmall,
                color = colors.textDim,
            )
        }
        roundsError?.let { message ->
            Text(
                text = message,
                style = MaterialTheme.typography.labelSmall,
                color = colors.qualityRed,
            )
        }
    }
}

/** The Checkpoints section with nothing to list: no run, or a run that wrote nothing yet. */
@Composable
internal fun CheckpointsEmptyCard() {
    PorcelainCard {
        Text(
            "No checkpoints or sample images for this run yet.",
            style = MaterialTheme.typography.bodyMedium,
            color = rankoColors.textDim,
        )
    }
}

/** A failed generation, above the section it belongs to. */
@Composable
internal fun GenerationErrorLine(message: String) {
    Text(
        text = "Generation failed: $message",
        style = MaterialTheme.typography.labelSmall,
        color = rankoColors.qualityRed,
        maxLines = 3,
        overflow = TextOverflow.Ellipsis,
    )
}

/** A pin the helper refused — no run resolved, or the checkpoint file is not there any more. */
@Composable
internal fun PinsErrorLine(message: String) {
    Text(
        text = "Pin failed: $message",
        style = MaterialTheme.typography.labelSmall,
        color = rankoColors.qualityRed,
        maxLines = 3,
        overflow = TextOverflow.Ellipsis,
    )
}

/** Where the run's pins are kept, so the state the user asked for is findable on disk. */
@Composable
internal fun PinnedHintLine(file: String?) {
    Text(
        text = "Pinned checkpoints first · kept in ${file ?: "checkpoint_pins.json"}",
        style = MaterialTheme.typography.labelSmall,
        color = rankoColors.textDim,
        maxLines = 1,
        overflow = TextOverflow.Ellipsis,
    )
}

/** The line between the pinned cards and the rest of the section, with the split it makes. */
@Composable
internal fun CheckpointsDivider(pinned: Int, rest: Int) {
    val colors = rankoColors
    Row(
        modifier = Modifier.fillMaxWidth().padding(vertical = 2.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        HorizontalDivider(modifier = Modifier.weight(1f), color = colors.accentPink.copy(alpha = 0.35f))
        Text(
            text = "$pinned pinned · $rest more",
            style = MaterialTheme.typography.labelSmall,
            fontWeight = FontWeight.SemiBold,
            color = colors.textDim,
        )
        HorizontalDivider(modifier = Modifier.weight(1f), color = colors.accentPink.copy(alpha = 0.35f))
    }
}

/**
 * One checkpoint's "Save As" state: the copy in flight, where it landed, or why it failed.
 * Shared by the Ctrl+click panel and the Checkpoints section's cards, which are the two places a
 * checkpoint can be saved from.
 */
@Composable
internal fun CheckpointExportStatus(inFlight: Boolean, result: CheckpointExport?) {
    val colors = rankoColors
    if (inFlight) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            LinearProgressIndicator(
                color = colors.accentPink,
                trackColor = colors.accentPink.copy(alpha = 0.18f),
                modifier = Modifier.weight(1f).height(4.dp),
            )
            Text("Saving…", style = MaterialTheme.typography.labelSmall, color = colors.accentPink)
        }
    }
    result?.savedPath?.let { path ->
        Text(
            text = "Saved → $path",
            style = MaterialTheme.typography.labelSmall,
            color = colors.qualityGreen,
            maxLines = 2,
            overflow = TextOverflow.Ellipsis,
        )
    }
    result?.error?.let { message ->
        Text(
            text = "Save failed: $message",
            style = MaterialTheme.typography.labelSmall,
            color = colors.qualityRed,
            maxLines = 3,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

/**
 * One checkpoint's "Send to Automation" state: the copy (and the trigger guess) in flight, what
 * landed in ComfyUI's LoRA folder, or why the send stopped before the page could switch.
 */
@Composable
internal fun SendToAutomationStatus(inFlight: Boolean, result: CheckpointSendResult?) {
    val colors = rankoColors
    if (inFlight) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            LinearProgressIndicator(
                color = colors.accentPink,
                trackColor = colors.accentPink.copy(alpha = 0.18f),
                modifier = Modifier.weight(1f).height(4.dp),
            )
            Text("Sending…", style = MaterialTheme.typography.labelSmall, color = colors.accentPink)
        }
    }
    result?.error?.let { message ->
        Text(
            text = "Send failed: $message",
            style = MaterialTheme.typography.labelSmall,
            color = colors.qualityRed,
            maxLines = 3,
            overflow = TextOverflow.Ellipsis,
        )
    }
    if (result != null && result.error == null) {
        val where = if (result.copied) "Copied to ComfyUI" else "Already in ComfyUI"
        Text(
            text = "$where · ${result.loraName} · trigger ${result.trigger.ifBlank { "(none)" }}",
            style = MaterialTheme.typography.labelSmall,
            color = colors.qualityGreen,
            maxLines = 2,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

/**
 * One card per LoRA checkpoint of the run being shown, with the images written at its step (the
 * training ones and any generated pass). A checkpoint with no images yet is still listed — that is
 * the point of a retunable cadence and an optional sampling switch — and can be sampled from here
 * whenever nothing else is using the GPU. Images are grouped into one horizontally scrolling column
 * per prompt; manual single-prompt generations lead the card in their own `Custom` columns.
 *
 * The card also carries the checkpoint's evaluation: the pass still running for it (progress and a
 * Cancel), or the newest finished one — its F1, a details block, or why it failed.
 *
 * A pinned checkpoint ([CheckpointRow.pinned]) leads the section, is drawn on an accent-tinted
 * surface so it stands apart from the rest, and carries the pin button that put it there; the pin
 * list is the run's own state, kept in its log directory by the helper.
 *
 * [spark] is the run's Avg Loss and [valSpark] its Val/Avg_Loss, each at a fixed 0.85 smooth. The
 * sparkline sits at a fixed width immediately left of Save As, as tall as the three header lines,
 * and its step axis is at most `± 2 × [saveEveryNSteps]` around this card. [saveEveryNSteps] is the
 * run's own snapshot; without one the chart is not drawn.
 */
@Composable
internal fun CheckpointRowCard(
    portrait: Boolean = false,
    row: CheckpointRow,
    samplesExpanded: Boolean = false,
    onToggleSamplesExpanded: (() -> Unit)? = null,
    spark: List<SparkPoint> = emptyList(),
    /** The run's Val/Avg_Loss at the same smooth; drawn gray beside [spark], empty for no curve. */
    valSpark: List<SparkPoint> = emptyList(),
    /** This run's snapshot `save_every_n_steps`. Null is not the repo file's value. */
    saveEveryNSteps: Int? = null,
    thumbSize: Float,
    showSetBadges: Boolean,
    newJobIds: Set<String>,
    gpuFree: Boolean,
    starting: Boolean,
    busyElsewhere: Boolean,
    startingEvaluation: Boolean,
    pinning: Boolean,
    pinEnabled: Boolean,
    exportInFlightPath: String?,
    exportResult: CheckpointExport?,
    /** Checkpoint whose "Send to Automation" is copying or guessing, if any. */
    sendInFlightPath: String? = null,
    /** What the last send put in ComfyUI and guessed, or why it stopped. */
    sendResult: CheckpointSendResult? = null,
    /** True while any card's clear is on its way to the helper, so the others stay inert. */
    clearingSamples: Boolean,
    /** What the last clear removed for this checkpoint, or why it failed. */
    clearSamplesResult: SampleClearResult?,
    /** Cache revision per sample path: set once a redraw has rewritten that file. */
    sampleRevisions: Map<String, String> = emptyMap(),
    /** Paths whose redraw is being planned, starting or rendering, so their ↻ button waits. */
    regeneratingPaths: Set<String> = emptySet(),
    /** Why the last redraw of this card failed, if it did. */
    regenerateError: RegenerateError? = null,
    onRegenerate: (SampleItem, CheckpointItem) -> Unit = { _, _ -> },
    onOpen: (SampleItem) -> Unit,
    onGenerate: (CheckpointItem) -> Unit,
    onEvaluate: (CheckpointItem, Int, String?) -> Unit,
    onCancelEvaluation: (String) -> Unit,
    /** Opens the evaluation panel on one job of this card. */
    onOpenEvaluation: (String) -> Unit,
    onTogglePin: (CheckpointItem) -> Unit,
    onSaveAs: (CheckpointItem) -> Unit,
    onSendToAutomation: (CheckpointItem) -> Unit,
    onClearSamples: (CheckpointItem) -> Unit,
) {
    val colors = rankoColors
    val checkpoint = row.checkpoint
    val slots = sampleSlots(row.samples, row.generated, newJobIds)
    val groups = sampleSlotGroups(slots)
    val groupLabels = sampleGroupLabels(groups, showSetBadges)
    val sampleScroll = rememberScrollState()
    val thumbWidth = thumbSize.dp
    val thumbHeight = thumbWidth * SAMPLE_THUMB_ASPECT
    val saving = exportInFlightPath != null && exportInFlightPath == checkpoint?.path
    val saveResult = exportResult?.takeIf { it.path == checkpoint?.path }
    val sending = sendInFlightPath != null && sendInFlightPath == checkpoint?.path
    val sentResult = sendResult?.takeIf { it.path == checkpoint?.path }
    var confirmClear by remember(checkpoint?.path) { mutableStateOf(false) }
    var localExpanded by remember(checkpointRowKey(row)) { mutableStateOf(false) }
    val isExpanded = onToggleSamplesExpanded?.let { samplesExpanded } ?: localExpanded
    val toggleExpanded = {
        if (onToggleSamplesExpanded != null) {
            onToggleSamplesExpanded()
        } else {
            localExpanded = !localExpanded
        }
    }

    PorcelainCard(emphasized = row.pinned) {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            val sparkStep = row.step?.takeIf { it >= 0 }?.toFloat()
            val cadence = saveEveryNSteps?.takeIf { it > 0 }
            @Composable
            fun Titles(modifier: Modifier) {
            val bt = row.blindTest
            Column(
                modifier = modifier,
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Box(
                    modifier = Modifier
                        .clip(rankoTokens.capsule)
                        .background(colors.accentPink.copy(alpha = if (checkpoint == null) 0.4f else 1f))
                        .padding(horizontal = 8.dp, vertical = 2.dp),
                ) {
                    Text(
                        text = checkpointRowLabel(row),
                        style = MaterialTheme.typography.labelMedium,
                        fontWeight = FontWeight.SemiBold,
                        color = Color.White,
                        maxLines = 1,
                        softWrap = false,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                if (row.pinned) {
                    Box(
                        modifier = Modifier
                            .clip(rankoTokens.capsule)
                            .background(colors.accentPink.copy(alpha = 0.18f))
                            .padding(horizontal = 8.dp, vertical = 2.dp),
                    ) {
                        Text(
                            text = "Pinned",
                            style = MaterialTheme.typography.labelMedium,
                            fontWeight = FontWeight.SemiBold,
                            color = colors.accentPink,
                            maxLines = 1,
                            softWrap = false,
                        )
                    }
                }
                if (bt != null && bt.matches > 0) {
                    val rank = bt.rank
                    val eloRounded = bt.rating.roundToInt()
                    val (badgeBg, badgeFg, badgeText) = when (rank) {
                        1 -> Triple(Color(0xFFFFD700).copy(alpha = 0.22f), Color(0xFFFFD700), "🏆 #1 · $eloRounded Elo")
                        2 -> Triple(Color(0xFF90CAF9).copy(alpha = 0.22f), Color(0xFF90CAF9), "🥈 #2 · $eloRounded Elo")
                        3 -> Triple(Color(0xFFFFB74D).copy(alpha = 0.22f), Color(0xFFFFB74D), "🥉 #3 · $eloRounded Elo")
                        else -> Triple(colors.bgCard, colors.textDim, "#$rank · $eloRounded Elo")
                    }
                    Box(
                        modifier = Modifier
                            .clip(rankoTokens.capsule)
                            .background(badgeBg)
                            .border(
                                BorderStroke(1.dp, if (rank <= 3) badgeFg.copy(alpha = 0.6f) else colors.stroke),
                                rankoTokens.capsule,
                            )
                            .padding(horizontal = 8.dp, vertical = 2.dp),
                    ) {
                        Text(
                            text = badgeText,
                            style = MaterialTheme.typography.labelMedium,
                            fontWeight = if (rank <= 3) FontWeight.Bold else FontWeight.SemiBold,
                            color = badgeFg,
                            maxLines = 1,
                            softWrap = false,
                        )
                    }
                }
                Text(
                    text = checkpoint?.dir ?: "samples only",
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.SemiBold,
                    color = colors.text,
                    maxLines = 1,
                    softWrap = false,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.weight(1f),
                )
            }

            if (checkpoint != null) {
                val btSubtitle = bt?.takeIf { it.matches > 0 }?.let {
                    val winPct = (it.winRate * 100).roundToInt()
                    " · Blind Test: $winPct% Win (${it.wins}W-${it.losses}L, ${it.matches} matches)"
                }.orEmpty()
                Text(
                    text = checkpointSubtitle(checkpoint) + btSubtitle,
                    style = MaterialTheme.typography.bodySmall,
                    color = colors.text,
                    maxLines = if (portrait) 1 else Int.MAX_VALUE,
                    softWrap = !portrait,
                    overflow = if (portrait) TextOverflow.Ellipsis else TextOverflow.Clip,
                )
                Text(
                    text = checkpoint.path,
                    style = MaterialTheme.typography.labelSmall,
                    color = colors.textDim,
                    maxLines = 1,
                    softWrap = false,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            }
            }

            @Composable
            fun SparkLine() {
            val step = sparkStep
            val every = cadence
            if (step != null && every != null && spark.size >= 2) {
                CheckpointLossSpark(
                    points = spark,
                    step = step,
                    saveEveryNSteps = every,
                    comparison = valSpark,
                    modifier = if (portrait) {
                        Modifier
                            .fillMaxWidth()
                            .height(CheckpointSparkMinHeight)
                    } else {
                        Modifier
                            .width(CheckpointSparkWidth)
                            .fillMaxHeight()
                            .heightIn(min = CheckpointSparkMinHeight)
                    }.semantics { contentDescription = "Avg Loss" },
                )
            }
            }

            @Composable
            fun Actions() {
            if (checkpoint != null) {
                Row(
                    modifier = if (portrait) {
                        Modifier.fillMaxWidth().horizontalScroll(rememberScrollState())
                    } else {
                        Modifier
                    },
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    val saveLabel = if (saving) "Saving…" else "Save As"
                    CapsuleButton(
                        text = saveLabel,
                        onClick = { onSaveAs(checkpoint) },
                        enabled = exportInFlightPath == null,
                        compact = true,
                    ) {
                        Icon(
                            Icons.Default.Save,
                            contentDescription = if (portrait) saveLabel else null,
                            modifier = Modifier.size(14.dp),
                        )
                        if (!portrait) {
                            Spacer(Modifier.width(6.dp))
                            Text(saveLabel, fontWeight = FontWeight.SemiBold, maxLines = 1, softWrap = false)
                        }
                    }
                    // Copies the LoRA into ComfyUI's models/loras when it is not there yet and
                    // hands it, with a guessed character trigger, to Automation → Universal (Beta).
                    // One send at a time, so the other cards wait for the one in flight.
                    val sendLabel = if (sending) "Sending…" else "Send to Automation"
                    CapsuleButton(
                        text = sendLabel,
                        onClick = { onSendToAutomation(checkpoint) },
                        enabled = sendInFlightPath == null,
                        compact = true,
                    ) {
                        Icon(
                            Icons.AutoMirrored.Filled.Send,
                            contentDescription = if (portrait) sendLabel else null,
                            modifier = Modifier.size(14.dp),
                        )
                        if (!portrait) {
                            Spacer(Modifier.width(6.dp))
                            Text(sendLabel, fontWeight = FontWeight.SemiBold, maxLines = 1, softWrap = false)
                        }
                    }
                    val label = if (starting) "Starting…" else "Generate samples"
                    CapsuleButton(
                        text = label,
                        onClick = { onGenerate(checkpoint) },
                        enabled = gpuFree && !starting && !busyElsewhere,
                        compact = true,
                    ) {
                        Icon(
                            Icons.Default.Add,
                            contentDescription = if (portrait) label else null,
                            modifier = Modifier.size(14.dp),
                        )
                        if (!portrait) {
                            Spacer(Modifier.width(6.dp))
                            Text(label, fontWeight = FontWeight.SemiBold, maxLines = 1, softWrap = false)
                        }
                    }
                    val evaluateLabel = if (startingEvaluation) "Starting…" else "Evaluate"
                    CapsuleButton(
                        text = evaluateLabel,
                        onClick = { onEvaluate(checkpoint, slots.size, cardEvaluation(row)?.id) },
                        enabled = gpuFree && !busyElsewhere && !startingEvaluation,
                        compact = true,
                    ) {
                        Icon(
                            Icons.Default.Star,
                            contentDescription = if (portrait) evaluateLabel else null,
                            modifier = Modifier.size(14.dp),
                        )
                        if (!portrait) {
                            Spacer(Modifier.width(6.dp))
                            Text(evaluateLabel, fontWeight = FontWeight.SemiBold, maxLines = 1, softWrap = false)
                        }
                    }
                    val pinLabel = when {
                        pinning -> "Pinning…"
                        row.pinned -> "Unpin"
                        else -> "Pin"
                    }
                    CapsuleButton(
                        text = pinLabel,
                        onClick = { onTogglePin(checkpoint) },
                        enabled = pinEnabled,
                        emphasized = row.pinned,
                        compact = true,
                    ) {
                        Icon(
                            imageVector = if (row.pinned) Icons.Filled.PushPin else Icons.Outlined.PushPin,
                            contentDescription = pinLabel,
                            modifier = Modifier.size(14.dp),
                        )
                    }
                    // Removes this card's pictures and the records that produced them, so the
                    // button asks first: an image cannot be rendered again, only drawn anew.
                    val clearLabel = if (clearingSamples) "Clearing…" else "Clear samples"
                    CapsuleButton(
                        text = clearLabel,
                        onClick = { confirmClear = true },
                        enabled = slots.isNotEmpty() && !clearingSamples && !busyElsewhere && gpuFree,
                        compact = true,
                    ) {
                        Icon(
                            Icons.Default.Delete,
                            contentDescription = if (portrait) clearLabel else null,
                            modifier = Modifier.size(14.dp),
                        )
                        if (!portrait) {
                            Spacer(Modifier.width(6.dp))
                            Text(clearLabel, fontWeight = FontWeight.SemiBold, maxLines = 1, softWrap = false)
                        }
                    }
                }
            }
            }

            if (portrait) {
                Column(
                    modifier = Modifier.fillMaxWidth(),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Titles(Modifier.fillMaxWidth())
                    SparkLine()
                    Actions()
                }
            } else {
                Row(
                    modifier = Modifier.fillMaxWidth().height(IntrinsicSize.Min),
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                    verticalAlignment = Alignment.Top,
                ) {
                    Titles(Modifier.weight(1f))
                    SparkLine()
                    Actions()
                }
            }

            if (slots.isEmpty()) {
                Text(
                    text = if (checkpoint != null) {
                        "No sample images for this checkpoint."
                    } else {
                        "No sample images left for this step."
                    },
                    style = MaterialTheme.typography.bodySmall,
                    color = colors.textDim,
                )
            } else {
                Row(
                    modifier = Modifier
                        .clip(RoundedCornerShape(6.dp))
                        .clickable(onClick = toggleExpanded)
                        .padding(vertical = 2.dp, horizontal = 2.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    Icon(
                        imageVector = if (isExpanded) Icons.Default.KeyboardArrowDown else Icons.AutoMirrored.Filled.KeyboardArrowRight,
                        contentDescription = if (isExpanded) "Collapse samples" else "Expand samples",
                        tint = colors.textDim,
                        modifier = Modifier.size(18.dp),
                    )
                    Text(
                        text = if (slots.size == 1) "1 image" else "${slots.size} images",
                        style = MaterialTheme.typography.labelSmall,
                        fontWeight = FontWeight.SemiBold,
                        color = colors.textDim,
                        maxLines = 1,
                        softWrap = false,
                    )
                }
                if (isExpanded) {
                    Row(
                        modifier = Modifier.fillMaxWidth().horizontalScroll(sampleScroll),
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                        verticalAlignment = Alignment.Top,
                    ) {
                        groups.forEachIndexed { groupIndex, group ->
                            Column(
                                modifier = Modifier.width(thumbWidth),
                                verticalArrangement = Arrangement.spacedBy(10.dp),
                                horizontalAlignment = Alignment.CenterHorizontally,
                            ) {
                                groupLabels[groupIndex]?.let { label ->
                                    Box(
                                        modifier = Modifier
                                            .clip(rankoTokens.capsule)
                                            .background(colors.accentLilac.copy(alpha = 0.85f))
                                            .padding(horizontal = 8.dp, vertical = 2.dp),
                                    ) {
                                        Text(
                                            text = label,
                                            style = MaterialTheme.typography.labelMedium,
                                            fontWeight = FontWeight.SemiBold,
                                            color = Color.White,
                                            maxLines = 1,
                                            softWrap = false,
                                        )
                                    }
                                }
                                group.slots.forEach { slot ->
                                    val path = slot.item.path
                                    SampleSlotCard(
                                        slot = slot,
                                        width = thumbWidth,
                                        height = thumbHeight,
                                        // The column heading carries the set; repeating `P1` on
                                        // every picture in it would only add noise.
                                        setBadge = null,
                                        rev = sampleRevisions[path].orEmpty(),
                                        regenerating = path in regeneratingPaths,
                                        // A manual single image belongs to no prompt set, so it has no
                                        // "current prompts" to redraw from and carries no button.
                                        onRegenerate = if (checkpoint != null && slot.item.setIndex >= 0) {
                                            { onRegenerate(slot.item, checkpoint) }
                                        } else {
                                            null
                                        },
                                        regenerateEnabled = gpuFree && !starting && !busyElsewhere && !clearingSamples,
                                        onOpen = { onOpen(slot.item) },
                                    )
                                }
                            }
                        }
                    }
                } else {
                    val visibleSlots = slots.take(6)
                    val remainingCount = slots.size - 6
                    Row(
                        modifier = Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        visibleSlots.forEach { slot ->
                            val path = slot.item.path
                            SampleSlotCard(
                                slot = slot,
                                width = thumbWidth,
                                height = thumbHeight,
                                setBadge = if (showSetBadges && slot.item.setIndex >= 0) "P${slot.item.setIndex + 1}" else null,
                                rev = sampleRevisions[path].orEmpty(),
                                regenerating = path in regeneratingPaths,
                                onRegenerate = if (checkpoint != null && slot.item.setIndex >= 0) {
                                    { onRegenerate(slot.item, checkpoint) }
                                } else {
                                    null
                                },
                                regenerateEnabled = gpuFree && !starting && !busyElsewhere && !clearingSamples,
                                onOpen = { onOpen(slot.item) },
                            )
                        }
                        if (remainingCount > 0) {
                            Box(
                                modifier = Modifier
                                    .width(thumbWidth)
                                    .height(thumbHeight)
                                    .clip(rankoTokens.card)
                                    .background(colors.bgCard)
                                    .border(BorderStroke(1.dp, colors.stroke), rankoTokens.card)
                                    .clickable(onClick = toggleExpanded),
                                contentAlignment = Alignment.Center,
                            ) {
                                Column(
                                    horizontalAlignment = Alignment.CenterHorizontally,
                                    verticalArrangement = Arrangement.spacedBy(4.dp),
                                    modifier = Modifier.padding(6.dp),
                                ) {
                                    Icon(
                                        imageVector = Icons.Default.Image,
                                        contentDescription = "+$remainingCount Photos",
                                        tint = colors.accentPink,
                                        modifier = Modifier.size(24.dp),
                                    )
                                    Text(
                                        text = "+$remainingCount Photos",
                                        style = MaterialTheme.typography.labelSmall,
                                        fontWeight = FontWeight.Bold,
                                        color = colors.accentPink,
                                        maxLines = 1,
                                        softWrap = false,
                                    )
                                }
                            }
                        }
                    }
                }
            }

            val running = row.running
            generatedJobSetProgress(running)?.let { progress ->
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    val total = running?.totalImages ?: 0
                    LinearProgressIndicator(
                        progress = {
                            if (total > 0) {
                                (running?.imagesDone ?: 0).toFloat().coerceAtMost(total.toFloat()) / total
                            } else {
                                0f
                            }
                        },
                        modifier = Modifier.weight(1f).height(4.dp),
                    )
                    Text(progress, style = MaterialTheme.typography.labelSmall, color = colors.accentPink)
                    if (running != null && isEvaluation(running)) {
                        CapsuleButton(
                            text = "Cancel",
                            onClick = { onCancelEvaluation(running.id) },
                            compact = true,
                        )
                    }
                }
            }

            // A score is worth showing wherever its images are — the card, or a `samples only` row
            // for a step whose weights a Reset removed. The card carries the entry point only: the
            // result itself lives in the evaluation panel, where it stays readable.
            val evaluation = cardEvaluation(row)
            if (evaluation != null) {
                val entryLabel = when {
                    evaluation.state == "running" -> "Evaluation · running…"
                    evaluation.error != null -> "Evaluation · failed"
                    evaluation.scores != null -> "Evaluation · " +
                        (evaluationRecallHeadline(evaluation.scores) ?: "scored")
                    else -> "Evaluation"
                }
                CapsuleButton(
                    text = entryLabel,
                    onClick = { onOpenEvaluation(evaluation.id) },
                    compact = true,
                )
            }

            if (checkpoint != null) {
                CheckpointExportStatus(inFlight = saving, result = saveResult)
            }
            if (checkpoint != null) {
                SendToAutomationStatus(inFlight = sending, result = sentResult)
            }
            if (checkpoint != null) {
                ClearedSamplesStatus(result = clearSamplesResult)
            }
            regenerateError?.let { error ->
                Text(
                    text = "Regenerate failed: ${error.message}",
                    style = MaterialTheme.typography.labelSmall,
                    color = colors.qualityRed,
                    maxLines = 3,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            if (checkpoint != null && slots.isEmpty() && !gpuFree) {
                Text(
                    text = "Pause or stop the run to render this checkpoint's sample sets.",
                    style = MaterialTheme.typography.labelSmall,
                    color = colors.textDim,
                )
            }
            if (busyElsewhere) {
                Text(
                    text = "Another generation is using the GPU.",
                    style = MaterialTheme.typography.labelSmall,
                    color = colors.textDim,
                )
            }
        }
    }

    if (confirmClear && checkpoint != null) {
        AlertDialog(
            onDismissRequest = { confirmClear = false },
            title = { Text(CLEAR_SAMPLES_CONFIRM_TITLE) },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text(
                        clearSamplesConfirmText(
                            images = slots.size,
                            jobs = row.generated.size,
                            step = row.step,
                        )
                    )
                    Text(
                        text = checkpoint.path,
                        style = MaterialTheme.typography.bodySmall,
                        color = colors.textDim,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
            },
            confirmButton = {
                TextButton(
                    onClick = {
                        confirmClear = false
                        onClearSamples(checkpoint)
                    }
                ) { Text("Clear") }
            },
            dismissButton = {
                TextButton(onClick = { confirmClear = false }) { Text("Cancel") }
            },
        )
    }
}

/**
 * Floating panel for a Ctrl+click on the Avg Loss chart: the clicked step with its training scalars,
 * the checkpoint nearest to it, that step's samples, and a form that generates one extra sample from
 * the checkpoint. Sized to its content, resizable by its bottom-right grip. Clicking the scrim, the
 * close button or Esc dismisses.
 */
@Composable
private fun CheckpointPanelOverlay(
    pick: ChartPickState,
    metrics: Map<String, List<MetricPoint>>,
    samples: Map<String, List<SampleItem>>,
    generatedJobs: List<GeneratedSampleJob>,
    generatedError: String?,
    originInRoot: Offset,
    userSize: DpSize?,
    previewOpen: Boolean,
    gpuFree: Boolean,
    newJobIds: Set<String>,
    exportInFlightPath: String?,
    exportResult: CheckpointExport?,
    pinned: Boolean,
    pinning: Boolean,
    pinEnabled: Boolean,
    pinsError: String?,
    onResize: (DpSize) -> Unit,
    onOpenSample: (SampleItem) -> Unit,
    onSaveAs: (CheckpointItem) -> Unit,
    onTogglePin: (CheckpointItem) -> Unit,
    onToggleForm: () -> Unit,
    onUpdateForm: (ChartPickState.() -> ChartPickState) -> Unit,
    onGenerate: (Int?) -> Unit,
    onClose: () -> Unit,
    /** Cache revision per sample path: set once a redraw has rewritten that file. */
    sampleRevisions: Map<String, String> = emptyMap(),
    regeneratingPaths: Set<String> = emptySet(),
    onRegenerate: (SampleItem, CheckpointItem) -> Unit = { _, _ -> },
) {
    val colors = rankoColors
    val density = LocalDensity.current
    val focusRequester = remember { FocusRequester() }
    LaunchedEffect(pick.step, previewOpen) {
        if (!previewOpen) focusRequester.requestFocus()
    }

    val checkpointStep = pick.checkpoint?.step
    val exactSamples = samplesForStep(samples, checkpointStep)
    val fallbackStep = if (exactSamples.isEmpty()) nearestSampledStep(samples, checkpointStep) else null
    val shownStep = fallbackStep ?: checkpointStep
    val trainingSamples = if (fallbackStep != null) samplesForStep(samples, fallbackStep) else exactSamples
    // Generated images join the row they belong to, so they sit next to the step's own samples.
    val slots = sampleSlots(
        trainingSamples,
        panelJobsForStep(generatedJobs, shownStep, pick.checkpoint),
        newJobIds,
    )

    BoxWithConstraints(
        modifier = Modifier
            .fillMaxSize()
            .background(colors.bgApp.copy(alpha = 0.35f))
            .focusRequester(focusRequester)
            .focusable()
            .onPreviewKeyEvent { event ->
                if (event.type == KeyEventType.KeyDown && event.key == Key.Escape) {
                    onClose()
                    true
                } else {
                    false
                }
            }
            .clickable(
                indication = null,
                interactionSource = remember { MutableInteractionSource() },
                onClick = onClose,
            ),
    ) {
        val maxPanelWidth = minOf(PANEL_MAX_WIDTH, maxWidth - 24.dp)
        val maxPanelHeight = minOf(PANEL_MAX_HEIGHT, maxHeight - 24.dp)
        val columns = sampleColumns(slots.size.coerceAtLeast(1))
        val defaultWidth = checkpointPanelWidth(maxPanelWidth, sampleThumbWidth(maxPanelWidth, columns), columns)
        val size = userSize?.let { clampPanelSize(it.width, it.height, maxPanelWidth, maxPanelHeight) }
        val panelWidth = size?.width ?: defaultWidth
        val panelHeight = size?.height
        // Slots follow whatever width the panel ended up with, so dragging it scales the samples.
        val slotWidth = sampleSlotWidth(panelWidth, columns)
        val slotHeight = slotWidth * SAMPLE_THUMB_ASPECT

        val gapPx = with(density) { PANEL_GAP.toPx() }
        val marginPx = with(density) { 8.dp.toPx() }
        val bounds = Size(
            with(density) { maxWidth.toPx() },
            with(density) { maxHeight.toPx() },
        )
        val origin = clampPanelOrigin(
            origin = placePanelOrigin(
                anchor = Offset(pick.anchor.x - originInRoot.x, pick.anchor.y - originInRoot.y),
                panelWidth = with(density) { defaultWidth.toPx() },
                minVisibleHeight = with(density) { minOf(PANEL_MIN_HEIGHT, maxPanelHeight).toPx() },
                bounds = bounds,
                gap = gapPx,
                margin = marginPx,
            ),
            panelSize = Size(
                with(density) { panelWidth.toPx() },
                with(density) { (panelHeight ?: maxPanelHeight).toPx() },
            ),
            bounds = bounds,
            margin = marginPx,
        )

        // Measured size, so a resize drag starts from what is actually on screen (the automatic
        // height is content-driven and not known before layout).
        val measured = remember { mutableStateOf(IntSize.Zero) }

        Box(
            modifier = Modifier
                .offset { IntOffset(origin.x.roundToInt(), origin.y.roundToInt()) }
                .width(panelWidth)
                .then(if (panelHeight != null) Modifier.height(panelHeight) else Modifier)
                .onGloballyPositioned { measured.value = it.size }
                // Swallow clicks so the panel does not dismiss itself.
                .clickable(
                    indication = null,
                    interactionSource = remember { MutableInteractionSource() },
                    onClick = {},
                ),
        ) {
            PorcelainCard(
                // A dragged height is a promise: the card has to fill it, otherwise it would wrap its
                // content and leave the resize grip floating below the visible panel.
                modifier = if (panelHeight != null) Modifier.fillMaxHeight() else Modifier,
            ) {
                Column(
                    modifier = Modifier
                        .heightIn(max = (panelHeight ?: maxPanelHeight) - PANEL_CARD_PADDING)
                        .verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    CheckpointPanelBody(
                        pick = pick,
                        metrics = metrics,
                        generatedJobs = generatedJobs,
                        generatedError = generatedError,
                        shownStep = shownStep,
                        slots = slots,
                        fallbackFromStep = fallbackStep?.let { checkpointStep },
                        slotWidth = slotWidth,
                        slotHeight = slotHeight,
                        gpuFree = gpuFree,
                        showSetBadges = showsSampleSetBadges(samples),
                        exportInFlightPath = exportInFlightPath,
                        exportResult = exportResult,
                        pinned = pinned,
                        pinning = pinning,
                        pinEnabled = pinEnabled,
                        pinsError = pinsError,
                        sampleRevisions = sampleRevisions,
                        regeneratingPaths = regeneratingPaths,
                        onRegenerate = onRegenerate,
                        onOpenSample = onOpenSample,
                        onSaveAs = onSaveAs,
                        onTogglePin = onTogglePin,
                        onToggleForm = onToggleForm,
                        onUpdateForm = onUpdateForm,
                        onGenerate = onGenerate,
                        onClose = onClose,
                    )
                }
            }

            ResizeGrip(
                modifier = Modifier.align(Alignment.BottomEnd),
                onDrag = { dragX, dragY ->
                    with(density) {
                        val base = if (measured.value.width > 0 && measured.value.height > 0) {
                            DpSize(measured.value.width.toDp(), measured.value.height.toDp())
                        } else {
                            DpSize(panelWidth, panelHeight ?: maxPanelHeight)
                        }
                        onResize(
                            clampPanelSize(
                                base.width + dragX.toDp(),
                                base.height + dragY.toDp(),
                                maxPanelWidth,
                                maxPanelHeight,
                            ),
                        )
                    }
                },
            )
        }
    }
}

/** Bottom-right grip: drag to resize the panel for the rest of the session. */
@Composable
private fun ResizeGrip(
    modifier: Modifier = Modifier,
    onDrag: (Float, Float) -> Unit,
) {
    val colors = rankoColors
    Box(
        modifier = modifier
            .size(22.dp)
            .pointerHoverIcon(pointerIconNwseResize)
            .pointerInput(Unit) {
                detectDragGestures { change, dragAmount ->
                    change.consume()
                    onDrag(dragAmount.x, dragAmount.y)
                }
            },
        contentAlignment = Alignment.Center,
    ) {
        Canvas(modifier = Modifier.size(11.dp)) {
            val stroke = 1.5f
            val color = colors.textDim.copy(alpha = 0.75f)
            for (i in 1..3) {
                val offset = i * 3.5f
                drawLine(
                    color = color,
                    start = Offset(size.width - offset, size.height),
                    end = Offset(size.width, size.height - offset),
                    strokeWidth = stroke,
                )
            }
        }
    }
}

@Composable
private fun CheckpointPanelBody(
    pick: ChartPickState,
    metrics: Map<String, List<MetricPoint>>,
    generatedJobs: List<GeneratedSampleJob>,
    generatedError: String?,
    shownStep: Int?,
    slots: List<SampleSlot>,
    fallbackFromStep: Int?,
    slotWidth: Dp,
    slotHeight: Dp,
    gpuFree: Boolean,
    showSetBadges: Boolean,
    exportInFlightPath: String?,
    exportResult: CheckpointExport?,
    pinned: Boolean,
    pinning: Boolean,
    pinEnabled: Boolean,
    pinsError: String?,
    onOpenSample: (SampleItem) -> Unit,
    onSaveAs: (CheckpointItem) -> Unit,
    onTogglePin: (CheckpointItem) -> Unit,
    onToggleForm: () -> Unit,
    onUpdateForm: (ChartPickState.() -> ChartPickState) -> Unit,
    onGenerate: (Int?) -> Unit,
    onClose: () -> Unit,
    sampleRevisions: Map<String, String> = emptyMap(),
    regeneratingPaths: Set<String> = emptySet(),
    onRegenerate: (SampleItem, CheckpointItem) -> Unit = { _, _ -> },
) {
    val colors = rankoColors
    val pickedStep = pick.step.roundToInt()

    Row(modifier = Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        Column(modifier = Modifier.weight(1f)) {
            Text(
                text = "Step $pickedStep",
                style = MaterialTheme.typography.titleSmall,
                fontWeight = FontWeight.SemiBold,
                color = colors.text,
            )
            Text(
                text = "Ctrl+clicked point on the Avg Loss chart",
                style = MaterialTheme.typography.labelSmall,
                color = colors.textDim,
            )
        }
        if (pick.isLoading) {
            CircularProgressIndicator(modifier = Modifier.size(14.dp), strokeWidth = 2.dp)
        }
        IconButton(onClick = onClose, modifier = Modifier.size(28.dp)) {
            Icon(Icons.Default.Close, contentDescription = "Close", tint = colors.text, modifier = Modifier.size(18.dp))
        }
    }

    MatchedCheckpointBlock(
        checkpoint = pick.checkpoint,
        pickedStep = pickedStep,
        isLoading = pick.isLoading,
    )

    TrainingInfoChips(metrics = metrics, step = pick.step)

    pick.error?.let { message ->
        Text(message, style = MaterialTheme.typography.labelSmall, color = colors.qualityRed)
    }
    pinsError?.let { message ->
        Text("Pin failed: $message", style = MaterialTheme.typography.labelSmall, color = colors.qualityRed)
    }

    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        val savingCheckpoint = exportInFlightPath != null &&
            exportInFlightPath == pick.checkpoint?.path
        val pinLabel = when {
            pinning -> "Pinning…"
            pinned -> "Unpin"
            else -> "Pin"
        }
        CapsuleButton(
            text = pinLabel,
            onClick = { pick.checkpoint?.let(onTogglePin) },
            enabled = pick.checkpoint != null && pinEnabled,
            emphasized = pinned,
            compact = true,
        ) {
            Icon(
                imageVector = if (pinned) Icons.Filled.PushPin else Icons.Outlined.PushPin,
                contentDescription = pinLabel,
                modifier = Modifier.size(16.dp),
            )
            Spacer(Modifier.width(6.dp))
            Text(pinLabel, fontWeight = FontWeight.SemiBold)
        }
        CapsuleButton(
            text = if (savingCheckpoint) "Saving…" else "Save As",
            onClick = { pick.checkpoint?.let(onSaveAs) },
            enabled = pick.checkpoint != null && exportInFlightPath == null,
            compact = true,
        ) {
            Icon(Icons.Default.Save, contentDescription = null, modifier = Modifier.size(16.dp))
            Spacer(Modifier.width(6.dp))
            Text(
                text = if (savingCheckpoint) "Saving…" else "Save As",
                fontWeight = FontWeight.SemiBold,
            )
        }
        CapsuleButton(
            text = "Generate sample",
            onClick = onToggleForm,
            enabled = pick.checkpoint != null,
            compact = true,
            emphasized = pick.isFormOpen,
        ) {
            Icon(Icons.Default.Add, contentDescription = null, modifier = Modifier.size(16.dp))
            Spacer(Modifier.width(6.dp))
            Text("Generate sample", fontWeight = FontWeight.SemiBold)
        }
    }

    CheckpointExportStatus(
        inFlight = exportInFlightPath != null && exportInFlightPath == pick.checkpoint?.path,
        result = exportResult?.takeIf { it.path == pick.checkpoint?.path },
    )

    if (pick.isFormOpen) {
        GenerateSamplePanel(
            pick = pick,
            generatedJobs = generatedJobs,
            generatedError = generatedError,
            gpuFree = gpuFree,
            onUpdateForm = onUpdateForm,
            onGenerate = { onGenerate(shownStep) },
        )
    }

    SampleRow(
        pick = pick,
        shownStep = shownStep,
        fallbackFromStep = fallbackFromStep,
        slots = slots,
        slotWidth = slotWidth,
        slotHeight = slotHeight,
        showSetBadges = showSetBadges,
        sampleRevisions = sampleRevisions,
        regeneratingPaths = regeneratingPaths,
        regenerateEnabled = gpuFree && runningJob(generatedJobs) == null,
        // No checkpoint means no weights to redraw from, so the row carries no button at all.
        onRegenerate = pick.checkpoint?.let { checkpoint ->
            { sample: SampleItem -> onRegenerate(sample, checkpoint) }
        },
        onOpenSample = onOpenSample,
    )
}

/** The checkpoint the click matched, leading the panel: name, own step, distance and identity. */
@Composable
private fun MatchedCheckpointBlock(
    checkpoint: CheckpointItem?,
    pickedStep: Int,
    isLoading: Boolean,
) {
    val colors = rankoColors
    val tokens = rankoTokens

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(tokens.panel)
            .background(colors.accentPink.copy(alpha = 0.12f))
            .border(1.dp, colors.accentPink.copy(alpha = 0.35f), tokens.panel)
            .padding(horizontal = 12.dp, vertical = 10.dp),
        verticalArrangement = Arrangement.spacedBy(3.dp),
    ) {
        Text(
            text = "MATCHED CHECKPOINT",
            style = MaterialTheme.typography.labelSmall,
            fontWeight = FontWeight.SemiBold,
            color = colors.accentPink,
        )
        when {
            checkpoint != null -> {
                Text(
                    text = checkpoint.dir.ifBlank { checkpoint.filename },
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.Bold,
                    color = colors.text,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    checkpoint.step?.let { step ->
                        StepBadge(step = step, final = checkpoint.final)
                    }
                    checkpointStepDistance(checkpoint.step, pickedStep)?.let { distance ->
                        Text(
                            text = distance,
                            style = MaterialTheme.typography.labelSmall,
                            fontWeight = FontWeight.SemiBold,
                            color = colors.accentPink,
                        )
                    }
                }
                Text(
                    text = checkpointSubtitle(checkpoint),
                    style = MaterialTheme.typography.bodySmall,
                    color = colors.text,
                )
                Text(
                    text = checkpoint.path,
                    style = MaterialTheme.typography.labelSmall,
                    color = colors.textDim,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis,
                )
            }

            isLoading -> Text(
                text = "Scanning run checkpoints…",
                style = MaterialTheme.typography.bodySmall,
                color = colors.textDim,
            )

            else -> Text(
                text = "No checkpoints found for this run yet.",
                style = MaterialTheme.typography.bodySmall,
                color = colors.textDim,
            )
        }
    }
}

@Composable
private fun StepBadge(step: Int, final: Boolean) {
    val colors = rankoColors
    Box(
        modifier = Modifier
            .clip(rankoTokens.panel)
            .background(colors.accentPink)
            .padding(horizontal = 8.dp, vertical = 2.dp),
    ) {
        Text(
            text = if (final) "step $step · final" else "step $step",
            style = MaterialTheme.typography.labelMedium,
            fontWeight = FontWeight.SemiBold,
            color = Color.White,
        )
    }
}

/** Training scalars at the clicked step: loss and both learning rates the trainer logs. */
@Composable
private fun TrainingInfoChips(metrics: Map<String, List<MetricPoint>>, step: Float) {
    val stats = trainingInfoAt(metrics, step)
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Text(
            text = "TRAINING AT STEP ${step.roundToInt()}",
            style = MaterialTheme.typography.labelSmall,
            fontWeight = FontWeight.SemiBold,
            color = rankoColors.textDim,
        )
        FlowRow(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(18.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            stats.forEach { stat ->
                CompactMetric(label = stat.label, value = stat.value)
            }
        }
    }
}

/** Prompt/CFG form for one extra sample of the matched checkpoint. */
@Composable
private fun GenerateSamplePanel(
    pick: ChartPickState,
    generatedJobs: List<GeneratedSampleJob>,
    generatedError: String?,
    /** True while a generation may start: no live trainer is using the GPU (a paused one is ok). */
    gpuFree: Boolean,
    onUpdateForm: (ChartPickState.() -> ChartPickState) -> Unit,
    onGenerate: () -> Unit,
) {
    val colors = rankoColors
    val running = runningJob(generatedJobs)
    val busy = pick.isGenerating || running != null

    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        HorizontalDivider(color = colors.stroke.copy(alpha = 0.5f))
        GenerateTextField(
            label = "Prompt",
            value = pick.prompt,
            onValueChange = { text -> onUpdateForm { copy(prompt = text) } },
            minLines = 3,
        )
        GenerateTextField(
            label = "Negative prompt",
            value = pick.negativePrompt,
            onValueChange = { text -> onUpdateForm { copy(negativePrompt = text) } },
            minLines = 2,
        )
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            GenerateTextField(
                label = "CFG",
                value = pick.cfg,
                onValueChange = { text -> onUpdateForm { copy(cfg = text) } },
                modifier = Modifier.width(110.dp),
            )
            GenerateTextField(
                label = "Steps",
                value = pick.steps,
                onValueChange = { text -> onUpdateForm { copy(steps = text) } },
                modifier = Modifier.width(110.dp),
            )
            GenerateTextField(
                label = "Seed (0 = random)",
                value = pick.seed,
                onValueChange = { text -> onUpdateForm { copy(seed = text) } },
                modifier = Modifier.weight(1f),
            )
        }
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            CapsuleButton(
                text = "Generate",
                onClick = onGenerate,
                enabled = !busy && gpuFree && pick.checkpoint != null,
                emphasized = true,
                compact = true,
            )
            val note = when {
                busy -> "A generation is running…"
                !gpuFree -> "Pause the run, or stop it, to free the GPU"
                else -> "One extra image, saved next to this run's samples"
            }
            Text(
                text = note,
                style = MaterialTheme.typography.labelSmall,
                color = if (gpuFree) colors.textDim else colors.qualityRed,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis,
            )
        }
        generatedJobProgress(running)?.let { progress ->
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                val total = running?.totalSteps ?: 0
                val done = running?.currentStep ?: 0
                LinearProgressIndicator(
                    progress = { if (total > 0) (done.toFloat() / total).coerceIn(0f, 1f) else 0f },
                    modifier = Modifier.weight(1f).height(4.dp),
                )
                Text(progress, style = MaterialTheme.typography.labelSmall, color = colors.accentPink)
            }
        }
        pick.formError?.let { message ->
            Text(message, style = MaterialTheme.typography.labelSmall, color = colors.qualityRed)
        }
        generatedError?.let { message ->
            Text(
                text = "Generation failed: $message",
                style = MaterialTheme.typography.labelSmall,
                color = colors.qualityRed,
                maxLines = 4,
                overflow = TextOverflow.Ellipsis,
            )
        }
    }
}

@Composable
private fun GenerateTextField(
    label: String,
    value: String,
    onValueChange: (String) -> Unit,
    modifier: Modifier = Modifier,
    minLines: Int = 1,
) {
    OutlinedTextField(
        value = value,
        onValueChange = onValueChange,
        modifier = modifier,
        label = { Text(label) },
        singleLine = minLines == 1,
        minLines = minLines,
        textStyle = MaterialTheme.typography.bodySmall,
        colors = rankoFieldColors(),
        shape = rankoTokens.panel,
    )
}

/** This step's samples, with generated images beside them and highlighted. */
@Composable
private fun SampleRow(
    pick: ChartPickState,
    shownStep: Int?,
    fallbackFromStep: Int?,
    slots: List<SampleSlot>,
    slotWidth: Dp,
    slotHeight: Dp,
    showSetBadges: Boolean,
    onOpenSample: (SampleItem) -> Unit,
    sampleRevisions: Map<String, String> = emptyMap(),
    regeneratingPaths: Set<String> = emptySet(),
    regenerateEnabled: Boolean = false,
    onRegenerate: ((SampleItem) -> Unit)? = null,
) {
    val colors = rankoColors
    if (shownStep == null) return

    val training = slots.count { it.job == null }
    val generated = slots.size - training
    Spacer(Modifier.height(2.dp))
    Text(
        text = buildString {
            append("Samples at step ").append(shownStep)
            if (fallbackFromStep != null) append(" (nearest sampled step to ").append(fallbackFromStep).append(")")
            if (slots.isNotEmpty()) {
                append(" · ").append(training).append(" from training")
                if (generated > 0) append(" · ").append(generated).append(" generated")
            }
        },
        style = MaterialTheme.typography.labelSmall,
        color = colors.textDim,
    )
    if (slots.isEmpty()) {
        Text(
            text = "No sample images for this step yet.",
            style = MaterialTheme.typography.bodySmall,
            color = colors.textDim,
        )
        if (pick.checkpoint != null) {
            Text(
                text = "Use Generate sample above to make one from this checkpoint.",
                style = MaterialTheme.typography.labelSmall,
                color = colors.textDim,
            )
        }
        return
    }

    // Wraps instead of scrolling: extra generated images get their own row, nothing is clipped.
    FlowRow(
        modifier = Modifier.fillMaxWidth(),
        maxItemsInEachRow = SAMPLES_PER_ROW,
        horizontalArrangement = Arrangement.spacedBy(SAMPLE_SLOT_SPACING),
        verticalArrangement = Arrangement.spacedBy(SAMPLE_SLOT_SPACING),
    ) {
        slots.forEach { slot ->
            val path = slot.item.path
            SampleSlotCard(
                slot = slot,
                width = slotWidth,
                height = slotHeight,
                setBadge = if (showSetBadges) sampleSetBadge(slot.item.setIndex) else null,
                onOpen = { onOpenSample(slot.item) },
                rev = sampleRevisions[path].orEmpty(),
                regenerating = path in regeneratingPaths,
                onRegenerate = onRegenerate?.takeIf { slot.item.setIndex >= 0 }?.let { action ->
                    { action(slot.item) }
                },
                regenerateEnabled = regenerateEnabled,
            )
        }
    }
}

@Composable
private fun SampleSlotCard(
    slot: SampleSlot,
    width: Dp,
    height: Dp,
    setBadge: String?,
    onOpen: () -> Unit,
    /** Cache revision of the file: changes once a redraw has written over it. */
    rev: String = "",
    /** This path's redraw is being planned, started or rendered. */
    regenerating: Boolean = false,
    /** The redraw action, or null where the image has no set to redraw from. */
    onRegenerate: (() -> Unit)? = null,
    regenerateEnabled: Boolean = true,
) {
    val colors = rankoColors
    val generated = slot.job != null
    Column(
        horizontalAlignment = Alignment.CenterHorizontally,
        modifier = Modifier
            .width(width)
            .clip(rankoTokens.panel)
            .background(
                if (generated) colors.accentPink.copy(alpha = if (slot.isNew) 0.22f else 0.12f)
                else colors.bgCard.copy(alpha = 0.72f),
            )
            .then(
                if (generated) {
                    Modifier.border(
                        width = if (slot.isNew) 2.dp else 1.dp,
                        color = colors.accentPink.copy(alpha = if (slot.isNew) 1f else 0.6f),
                        shape = rankoTokens.panel,
                    )
                } else {
                    Modifier
                },
            )
            .pointerHoverIcon(pointerIconHand)
            .clickable(onClick = onOpen)
            .padding(bottom = 6.dp),
    ) {
        Box(modifier = Modifier.width(width).height(height)) {
            AsyncImage(
                model = BlobRef(
                    slot.item.path,
                    maxEdge = 512,
                    quality = LocalThumbnailQuality.current,
                    rev = rev,
                ),
                contentDescription = slot.item.filename,
                contentScale = ContentScale.Fit,
                filterQuality = FilterQuality.Low,
                modifier = Modifier.fillMaxSize().clip(rankoTokens.panel),
            )
            if (generated) {
                Text(
                    text = if (slot.isNew) "NEW" else "GENERATED",
                    style = MaterialTheme.typography.labelSmall,
                    fontWeight = FontWeight.SemiBold,
                    color = Color.White,
                    modifier = Modifier
                        .align(Alignment.TopStart)
                        .padding(3.dp)
                        .clip(rankoTokens.panel)
                        .background(colors.accentPink)
                        .padding(horizontal = 6.dp, vertical = 1.dp),
                )
            }
            if (setBadge != null) {
                Text(
                    text = setBadge,
                    style = MaterialTheme.typography.labelSmall,
                    fontWeight = FontWeight.SemiBold,
                    color = Color.White,
                    modifier = Modifier
                        .align(if (generated) Alignment.TopEnd else Alignment.TopStart)
                        .padding(3.dp)
                        .clip(rankoTokens.panel)
                        .background(colors.accentLilac.copy(alpha = 0.85f))
                        .padding(horizontal = 6.dp, vertical = 1.dp),
                )
            }
            if (onRegenerate != null) {
                RegenerateSampleButton(
                    regenerating = regenerating,
                    enabled = regenerateEnabled && !regenerating,
                    onClick = onRegenerate,
                    modifier = Modifier.align(Alignment.BottomEnd).padding(3.dp),
                )
            }
        }
        Spacer(Modifier.height(4.dp))
        Text(
            text = slot.job?.let { generatedJobCaption(it) } ?: slot.item.filename,
            style = MaterialTheme.typography.labelSmall,
            fontWeight = if (generated) FontWeight.SemiBold else FontWeight.Normal,
            color = if (generated) colors.accentPink else colors.textDim,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.padding(horizontal = 6.dp).width(width),
        )
    }
}

/** The ↻ disc on a thumbnail: redraw this one image over its own file. */
@Composable
private fun RegenerateSampleButton(
    regenerating: Boolean,
    enabled: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val colors = rankoColors
    // The brand amber with a white glyph, a dot in the picture's corner (21 dp across); dimmed
    // when the GPU is busy and it cannot run.
    // A plain Box rather than an `IconButton`: Material3's minimum touch target grows the layout
    // behind the caller's modifier, which painted a far larger disc than the clickable node.
    val live = enabled || regenerating
    Box(
        modifier = modifier
            .size(21.dp)
            .clip(CircleShape)
            .background(colors.accentPink.copy(alpha = if (live) 1f else 0.45f))
            .clickable(enabled = enabled, onClick = onClick)
            .pointerHoverIcon(pointerIconHand),
        contentAlignment = Alignment.Center,
    ) {
        if (regenerating) {
            CircularProgressIndicator(
                modifier = Modifier.size(10.5.dp),
                strokeWidth = 3.dp,
                color = Color.White.copy(alpha = if (live) 1f else 0.5f),
            )
        } else {
            Icon(
                imageVector = Icons.Default.Refresh,
                contentDescription = "Regenerate sample",
                tint = Color.White.copy(alpha = if (live) 1f else 0.5f),
                modifier = Modifier.size(12.dp),
            )
        }
    }
}

/**
 * Confirms one redraw. The image is written over itself and its bytes cannot be recovered, so the
 * card asks first; [confirm].warn is the plan's warning for an image that records no seed.
 */
@Composable
private fun RegenerateConfirmDialog(
    confirm: RegenerateConfirm,
    onConfirm: () -> Unit,
    onDismiss: () -> Unit,
) {
    val colors = rankoColors
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Regenerate sample?") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("${confirm.sample.filename} is redrawn in place; the original is replaced.")
                Text(
                    text = "The prompt, negative prompt, size, steps and CFG are the run's current " +
                        "sampling prompts for this image's set.",
                    style = MaterialTheme.typography.bodySmall,
                    color = colors.textDim,
                )
                confirm.warn?.let { warn ->
                    Text(
                        text = warn,
                        style = MaterialTheme.typography.bodySmall,
                        color = colors.qualityRed,
                    )
                }
            }
        },
        confirmButton = { TextButton(onClick = onConfirm) { Text("Regenerate") } },
        dismissButton = { TextButton(onClick = onDismiss) { Text("Cancel") } },
    )
}

private fun checkpointStepDistance(checkpointStep: Int?, pickedStep: Int): String? {
    if (checkpointStep == null) return null
    val delta = checkpointStep - pickedStep
    return when {
        delta == 0 -> "same step as the click point"
        delta < 0 -> "${-delta} steps before the click point"
        else -> "$delta steps after the click point"
    }
}

@Composable
private fun SamplePreviewOverlay(
    samples: List<SampleItem>,
    index: Int,
    revisions: Map<String, String>,
    onClose: () -> Unit,
    onPrev: () -> Unit,
    onNext: () -> Unit,
    portrait: Boolean,
) {
    ImagePreviewOverlay(
        images = samples.map {
            PreviewImage(path = it.path, title = it.filename, rev = revisions[it.path].orEmpty())
        },
        index = index,
        onClose = onClose,
        onPrev = onPrev,
        onNext = onNext,
        portrait = portrait,
    )
}

private fun JsonObject.string(key: String): String {
    val value = this[key]?.jsonPrimitive?.content
    return if (value.isNullOrBlank()) "N/A" else value
}

/** Flattened config value, or null when the helper has not answered yet. */
private fun JsonObject.int(key: String): Int? = this[key]?.jsonPrimitive?.intOrNull

/** Flattened config flag; a hand-edited `0`/`1` reads as a boolean too. */
private fun JsonObject.flag(key: String): Boolean? =
    this[key]?.jsonPrimitive?.let { it.booleanOrNull ?: (it.intOrNull?.let { value -> value != 0 }) }

private val PANEL_GAP = 16.dp
