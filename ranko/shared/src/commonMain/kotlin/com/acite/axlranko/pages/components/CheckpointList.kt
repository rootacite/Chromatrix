package com.acite.axlranko.pages.components

import com.acite.axlranko.model.CheckpointItem
import com.acite.axlranko.model.GeneratedSampleJob
import com.acite.axlranko.model.SampleItem

/** Upper bound of the pinned-sample row's "生成轮数" field. */
internal const val MAX_PINNED_ROUNDS: Int = 99

/**
 * One line of the Dashboard's Checkpoints section: a LoRA checkpoint with the samples written at
 * its step, or — when [checkpoint] is null — a step that only has images left (the weights were
 * deleted by a Reset, or a generation outlived its checkpoint).
 */
internal data class CheckpointRow(
    val checkpoint: CheckpointItem?,
    val step: Int?,
    val samples: List<SampleItem>,
    /** Finished generations at this step, newest first. */
    val generated: List<GeneratedSampleJob>,
    /** A pass still rendering for this checkpoint, if any. */
    val running: GeneratedSampleJob?,
    /** True when the user pinned this checkpoint; pinned rows lead the section. */
    val pinned: Boolean = false,
    /** Blind test ranking and rating for this checkpoint, if evaluated. */
    val blindTest: BlindTestLeaderboardRow? = null,
)

/**
 * Attaches blind test leaderboard records to checkpoint rows.
 */
internal fun attachBlindTestLeaderboard(
    rows: List<CheckpointRow>,
    leaderboard: List<BlindTestLeaderboardRow>,
): List<CheckpointRow> {
    if (leaderboard.isEmpty()) return rows
    fun norm(p: String): String = p.trim().trimEnd('/').replace('\\', '/')
    val byPath = leaderboard.associateBy { norm(it.checkpointPath) }
    return rows.map { row ->
        val blindRow = row.checkpoint?.path?.let { byPath[norm(it)] }
        if (blindRow != null && blindRow.matches > 0) {
            row.copy(blindTest = blindRow)
        } else {
            row
        }
    }
}

/**
 * Sorts checkpoint rows by Blind Test rating descending, win rate descending, uncertainty ascending.
 * Checkpoints not evaluated in Blind Test follow, ordered by newest step first.
 */
internal fun sortCheckpointRowsByBlindTest(
    rows: List<CheckpointRow>,
): List<CheckpointRow> {
    return rows.sortedWith(
        compareByDescending<CheckpointRow> { (it.blindTest?.matches ?: 0) > 0 }
            .thenByDescending { it.blindTest?.rating ?: Double.NEGATIVE_INFINITY }
            .thenByDescending { it.blindTest?.winRate ?: 0.0 }
            .thenBy { it.blindTest?.uncertainty ?: Double.MAX_VALUE }
            .thenByDescending { it.step ?: 0 }
    )
}


/**
 * The Checkpoints section, in the order [checkpoints] arrived (newest step first), with the
 * checkpoints in [pinned] lifted to the front.
 *
 * Pinning is a stable partition of the section's own order, not a second sort: the pinned block
 * keeps the newest-step-first order the rest of the section uses, so a pinned card never jumps
 * around when another checkpoint is saved. A pinned path that matches no checkpoint (Reset deleted
 * its weights) is simply not drawn — the pin stays in the file, where it can still be removed.
 *
 * The section is checkpoint-driven — an image always belongs to the checkpoint its save wrote — so
 * a job is attached by the checkpoint it names, and the step is only the fallback for a record that
 * names none. A step whose checkpoint is gone keeps its row, so Reset (which deletes weights and
 * keeps samples) never hides images, and any generated image a card did not claim lands in a
 * `samples only` row rather than nowhere at all.
 */
internal fun checkpointRows(
    checkpoints: List<CheckpointItem>,
    samples: Map<String, List<SampleItem>>,
    jobs: List<GeneratedSampleJob>,
    pinned: Set<String> = emptySet(),
): List<CheckpointRow> {
    val done = jobs.filter { jobShowsOnCard(it) }
    val rows = mutableListOf<CheckpointRow>()
    val claimedSteps = mutableSetOf<Int>()
    val claimedJobs = mutableSetOf<String>()

    for (checkpoint in checkpoints) {
        val step = checkpoint.step
        if (step != null) claimedSteps += step
        val own = done.filter { belongsTo(it, checkpoint) }
        claimedJobs += own.map { it.id }
        rows += CheckpointRow(
            checkpoint = checkpoint,
            step = step,
            samples = step?.let { samples[it.toString()] }.orEmpty(),
            generated = own.sortedByDescending { it.startedAt },
            running = runningJobForCheckpoint(jobs, checkpoint),
        )
    }

    // A row of its own for a step with images whose checkpoint is gone, and for any pass no card
    // claimed — its checkpoint was deleted, or another card sits at the same step under a
    // different path. A step a card already shows does not repeat that step's samples here.
    val unclaimed = done.filter { it.id !in claimedJobs }
    val keys = (
        samples.keys.filter { key -> key.toIntOrNull()?.let { it in claimedSteps } != true } +
            unclaimed.mapNotNull { it.step?.toString() }
        )
        .distinct()
        .sortedByDescending { it.toIntOrNull() ?: Int.MIN_VALUE }
    for (key in keys) {
        val step = key.toIntOrNull()
        val own = if (step != null && step in claimedSteps) emptyList() else samples[key].orEmpty()
        val generated = unclaimed.filter { it.step == step }.sortedByDescending { it.startedAt }
        if (own.isEmpty() && generated.isEmpty()) continue
        rows += CheckpointRow(
            checkpoint = null,
            step = step,
            samples = own,
            generated = generated,
            running = null,
        )
    }

    // Last resort: a pass from a checkpoint whose name and metadata both carry no step, which no
    // row above could claim. It still gets a card, so its images are reachable.
    val homeless = unclaimed.filter { it.step == null }
    if (homeless.isNotEmpty() && rows.none { it.checkpoint == null && it.step == null }) {
        rows += CheckpointRow(
            checkpoint = null,
            step = null,
            samples = emptyList(),
            generated = homeless.sortedByDescending { it.startedAt },
            running = null,
        )
    }

    if (pinned.isEmpty()) return rows
    val (onTop, rest) = rows.partition { it.checkpoint?.path in pinned }
    return (onTop + rest).map { row -> row.copy(pinned = row.checkpoint?.path in pinned) }
}

/**
 * Every image the Checkpoints section shows, in the order the page shows it: a card's manual
 * single-prompt images, then each prompt set's column, then the `samples only` rows.
 *
 * The fullscreen preview cycles this list, and a click resolves its index here — so building both
 * from the same rows is what keeps a rendered image openable. A pass whose job records no step (or
 * whose checkpoint is gone) is in a row like any other, rather than being dropped by a step-only
 * lookup and leaving its thumbnail inert.
 */
internal fun sectionImages(rows: List<CheckpointRow>): List<SampleItem> =
    rows.flatMap { row ->
        sampleSlotGroups(sampleSlots(row.samples, row.generated, emptySet()))
            .flatMap { group -> group.slots }
            .map { it.item }
    }

/** A job belongs to the card it names; the step is the fallback for a record that names none. */
private fun belongsTo(job: GeneratedSampleJob, checkpoint: CheckpointItem): Boolean =
    job.checkpoint == checkpoint.path ||
        (job.checkpoint.isBlank() && job.step != null && job.step == checkpoint.step)

/** The steps of the checkpoints that have one, ascending — what a range can cover. */
internal fun checkpointSteps(rows: List<CheckpointRow>): List<Int> =
    rows.mapNotNull { it.checkpoint?.step }.distinct().sorted()

/** The checkpoints a `[from, to]` range covers, oldest step first (the order a batch renders in). */
internal fun checkpointsInRange(rows: List<CheckpointRow>, from: Int, to: Int): List<CheckpointItem> =
    rows.mapNotNull { it.checkpoint }
        .filter { it.step != null && it.step in from..to }
        .sortedWith(compareBy({ it.step ?: 0 }, { it.dir }))

/**
 * Why a range cannot be started, or null when it can. The strings the user typed are checked here
 * so the button can be off with a reason beside it, before anything is sent.
 */
internal fun batchRangeError(rows: List<CheckpointRow>, from: String, to: String): String? {
    val fromStep = from.trim().toIntOrNull()
    val toStep = to.trim().toIntOrNull()
    if (from.trim().isEmpty() || to.trim().isEmpty()) return "Enter a step range"
    if (fromStep == null || toStep == null) return "Steps must be whole numbers"
    if (fromStep < 0 || toStep < 0) return "Steps must be >= 0"
    if (fromStep > toStep) return "From must not be greater than To"
    if (checkpointSteps(rows).isEmpty()) return "This run has no checkpoints with a step"
    if (checkpointsInRange(rows, fromStep, toStep).isEmpty()) {
        return "No checkpoints between step $fromStep and $toStep"
    }
    return null
}

/**
 * Lazy-list key of a row: the checkpoint file, which is unique, or the step of a `samples only`
 * row. Two checkpoints may share a step (a `_s{step:06d}` save that the run's end turned into a
 * `_final` one), so the path is the only safe key.
 */
internal fun checkpointRowKey(row: CheckpointRow): String =
    row.checkpoint?.path ?: "samples-only-${row.step ?: "unknown"}"

/** `step 3050 · final`, or `unknown step` for a file name that carries none. */
internal fun checkpointRowLabel(row: CheckpointRow): String = when (val step = row.step) {
    null -> "step unknown"
    -1 -> "step unknown"
    else -> if (row.checkpoint?.final == true) "step $step · final" else "step $step"
}
