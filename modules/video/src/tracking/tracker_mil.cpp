// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "../precomp.hpp"
#include "detail/tracker_mil_model.hpp"

#include "detail/tracker_feature_haar.impl.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <time.h>
#ifdef __ANDROID__
#include <android/log.h>
#include <sys/system_properties.h>
#endif

namespace cv {
inline namespace tracking {
namespace impl {

using detail::tracking::internal::TrackerFeatureHAAR;


namespace {
    // Development-only trace, sampled once per native call. No heap buffers,
    // scoring, clock reads or formatting are added while tracing is disabled.
    // Android: adb shell setprop debug.formfocus.mil.trace 1 (0 stops it).
    // Host: OPENCV_MIL_TRACE=1. Tracker instances already require serialized use.
    bool milTraceEnabled()
    {
#ifdef __ANDROID__
        char value[PROP_VALUE_MAX];
        return __system_property_get("debug.formfocus.mil.trace", value) == 1 && value[0] == '1';
#else
        const char* value = std::getenv("OPENCV_MIL_TRACE");
        return value && value[0] == '1' && value[1] == '\0';
#endif
    }

    unsigned long long milTraceTimeNs()
    {
        timespec time = {};
        if (clock_gettime(CLOCK_MONOTONIC, &time) != 0)
            return 0; // Missing diagnostic time cannot change tracker behavior.
        return static_cast<unsigned long long>(time.tv_sec) * 1000000000ULL + time.tv_nsec;
    }

    std::atomic<unsigned long long> nextMILTraceId(1);

    struct MILTrace
    {
        unsigned long long tracker, generation, update, startNs;
        const char* event;
        const char* reason;
        const char* phase;
        Rect before, proposed, accepted, output, localBest[2], recoveryCandidate;
        Rect trustedBefore, trustedAfter, provisional;
        const char* localDecision;
        double correctionDistance, correctionLimit;
        Size inputSize;
        double localScore[2], localSecond[2], proposalScore[2];
        double seedProposed, seedBest, seedAccepted, acceptedScore;
        double recoveryScore[4], recoverySecond[4], recoveryMovement, recoveryAllowance;
        double milBest, milSecond;
        size_t milCandidates, milNonfinite;
        float radius;
        int localSearched[2], recoverySearched[4], localAttempt, recoveryReference;
        int weakBefore, weakAfter, lostBefore, lostAfter, confirmsBefore, confirmsAfter;
        int agreementsBefore, agreementsAfter;
        bool suspectBefore, suspectAfter;
        bool found, proposalKept, trainRequested, classifierTrained, recentUpdated, rebuilt;
        bool verifierEnabled, recentDistinct;
        int protectedCount, protectedStreak, guardReference, anchorReference, historySlot;
        double guardProposed, guardCandidate, anchorScore, anchorBest;
        Point anchorOffset;
        bool guardVeto, anchorDisagrees, historyUpdated;
        double imageTime, motionInterval, motionSpeed, motionUncertainty, detectionRadius;
        Point2f motionDirection;
        bool timed, motionReliable;
        double fallbackScores[3];
        double fallbackBest, fallbackSecond;
        int fallbackReference;
    };

    void emitMILTrace(const MILTrace& t)
    {
        // One bounded record per call, including exceptions and every false
        // return. Rectangles use native input pixels; nan means not evaluated.
        // IDs are counters, never addresses. Logcat failure is diagnostic-only.
        const unsigned long long endNs = milTraceTimeNs();
        char line[3072];
        std::snprintf(line, sizeof(line),
            "v=4 tracker=%llu generation=%llu update=%llu event=%s start_ns=%llu end_ns=%llu "
            "found=%d reason=%s phase=%s input=%d,%d radius=%.3f "
            "before=%d,%d,%d,%d proposed=%d,%d,%d,%d accepted=%d,%d,%d,%d output=%d,%d,%d,%d "
            "mil_best=%.6f mil_second=%.6f mil_candidates=%zu mil_nonfinite=%zu local_attempt=%d proposal_kept=%d "
            "l0_searched=%d l0_best=%.6f l0_second=%.6f l0_proposal=%.6f l0_box=%d,%d,%d,%d "
            "l1_searched=%d l1_best=%.6f l1_second=%.6f l1_proposal=%.6f l1_box=%d,%d,%d,%d "
            "accepted_ncc=%.6f seed_proposed=%.6f seed_best=%.6f seed_accepted=%.6f "
            "train_requested=%d classifier_trained=%d recent_updated=%d rebuilt=%d "
            "verifier=%d recent_distinct=%d weak=%d,%d lost=%d,%d confirmations=%d,%d "
            "r0_searched=%d r0_best=%.6f r0_second=%.6f r1_searched=%d r1_best=%.6f r1_second=%.6f "
            "recovery_reference=%d recovery_box=%d,%d,%d,%d recovery_move=%.3f recovery_allowance=%.3f "
            "local_decision=%s correction=%.3f correction_limit=%.3f suspect=%d,%d agreements=%d,%d "
            "trusted_before=%d,%d,%d,%d trusted_after=%d,%d,%d,%d provisional=%d,%d,%d,%d "
            "protected_refs=%d protected_streak=%d guard_ref=%d guard_proposed=%.6f guard_candidate=%.6f guard_veto=%d "
            "anchor_ref=%d anchor_score=%.6f anchor_best=%.6f anchor_offset=%d,%d anchor_disagrees=%d "
            "history_updated=%d history_slot=%d "
            "image_time=%.9f timed=%d motion_dt=%.6f motion_speed=%.3f motion_uncertainty=%.3f "
            "detection_radius=%.3f motion_direction=%.3f,%.3f motion_reliable=%d "
            "fallback_ref=%d fallback_scores=%.6f,%.6f,%.6f fallback_best=%.6f fallback_second=%.6f "
            "r2_searched=%d r2_best=%.6f r2_second=%.6f r3_searched=%d r3_best=%.6f r3_second=%.6f",
            t.tracker, t.generation, t.update, t.event, t.startNs, endNs,
            t.found, t.reason, t.phase, t.inputSize.width, t.inputSize.height, t.radius,
            t.before.x, t.before.y, t.before.width, t.before.height,
            t.proposed.x, t.proposed.y, t.proposed.width, t.proposed.height,
            t.accepted.x, t.accepted.y, t.accepted.width, t.accepted.height,
            t.output.x, t.output.y, t.output.width, t.output.height,
            t.milBest, t.milSecond, t.milCandidates, t.milNonfinite, t.localAttempt, t.proposalKept,
            t.localSearched[0], t.localScore[0], t.localSecond[0], t.proposalScore[0],
            t.localBest[0].x, t.localBest[0].y, t.localBest[0].width, t.localBest[0].height,
            t.localSearched[1], t.localScore[1], t.localSecond[1], t.proposalScore[1],
            t.localBest[1].x, t.localBest[1].y, t.localBest[1].width, t.localBest[1].height,
            t.acceptedScore, t.seedProposed, t.seedBest, t.seedAccepted,
            t.trainRequested, t.classifierTrained, t.recentUpdated, t.rebuilt,
            t.verifierEnabled, t.recentDistinct, t.weakBefore, t.weakAfter,
            t.lostBefore, t.lostAfter, t.confirmsBefore, t.confirmsAfter,
            t.recoverySearched[0], t.recoveryScore[0], t.recoverySecond[0],
            t.recoverySearched[1], t.recoveryScore[1], t.recoverySecond[1], t.recoveryReference,
            t.recoveryCandidate.x, t.recoveryCandidate.y, t.recoveryCandidate.width, t.recoveryCandidate.height,
            t.recoveryMovement, t.recoveryAllowance,
            t.localDecision, t.correctionDistance, t.correctionLimit, t.suspectBefore, t.suspectAfter,
            t.agreementsBefore, t.agreementsAfter,
            t.trustedBefore.x, t.trustedBefore.y, t.trustedBefore.width, t.trustedBefore.height,
            t.trustedAfter.x, t.trustedAfter.y, t.trustedAfter.width, t.trustedAfter.height,
            t.provisional.x, t.provisional.y, t.provisional.width, t.provisional.height,
            t.protectedCount, t.protectedStreak, t.guardReference, t.guardProposed, t.guardCandidate, t.guardVeto,
            t.anchorReference, t.anchorScore, t.anchorBest, t.anchorOffset.x, t.anchorOffset.y,
            t.anchorDisagrees, t.historyUpdated, t.historySlot,
            t.imageTime, t.timed, t.motionInterval, t.motionSpeed, t.motionUncertainty,
            t.detectionRadius, t.motionDirection.x, t.motionDirection.y, t.motionReliable,
            t.fallbackReference, t.fallbackScores[0], t.fallbackScores[1], t.fallbackScores[2],
            t.fallbackBest, t.fallbackSecond,
            t.recoverySearched[2], t.recoveryScore[2], t.recoverySecond[2],
            t.recoverySearched[3], t.recoveryScore[3], t.recoverySecond[3]);
#ifdef __ANDROID__
        __android_log_write(ANDROID_LOG_DEBUG, "FormFocusMIL", line);
#else
        std::fprintf(stderr, "FormFocusMIL %s\n", line);
#endif
    }

    // Per-image learning policy. Localization/recovery thresholds remain separate;
    // accepted moving targets can adapt without changing recovery identity checks.
    constexpr double milLearningMinNcc = .45;
    constexpr int milLearningResumeObservations = 2;
    constexpr double milLearningAnchorMinNcc = .75;
    constexpr double milLearningAnchorMargin = .10;

    struct MILLocalChoice
    {
        bool accepted, keepProposal, disagreement;
        const char* reason;
    };

    // Base motion policy: a broad NCC peak can support nearby MIL positions.
    // Protected-reference checks below can veto even a small refinement or its
    // learning permission. Direction is absent: repetitions reverse.
    MILLocalChoice chooseMILLocalPosition(const double proposedScore, const double bestScore,
                                         const double seedProposed, const double seedBest,
                                         const double correction, const double correctionLimit,
                                         const bool validProposal)
    {
        if (validProposal && proposedScore >= .35 && proposedScore >= bestScore - .15)
            return {true, true, false, "proposal_supported"};
        if (validProposal && correction <= correctionLimit)
            return {true, false, false, "small_refinement"};
        // Original framing is supporting evidence only for a large correction,
        // never a mandatory similarity gate on ordinary moving observations.
        if (seedBest >= .65 && (!validProposal || seedBest >= seedProposed + .15))
            return {true, false, true, "seed_supported_correction"};
        if (validProposal && (proposedScore >= .35 || seedProposed >= .45))
            return {true, true, true, "provisional_proposal"};
        return {false, false, true, "unsupported_correction"};
    }

    // A weak/negative protected correlation cannot veto useful adaptation merely
    // because it is less bad at another pixel. The relative margin protects the
    // selected framing without requiring a high absolute seed score every frame.
    bool protectedMILCorrectionDisagrees(const double proposed, const double corrected)
    {
        return proposed >= .15 && proposed > corrected + .02;
    }

    // Two-pixel framing differences must have substantial independent support
    // before they freeze adaptation. This check never changes the returned box.
    bool protectedMILLearningDisagrees(const double center, const double best, const Point offset)
    {
        return best >= milLearningAnchorMinNcc && best > center + milLearningAnchorMargin &&
               (std::abs(offset.x) > 1 || std::abs(offset.y) > 1);
    }

    // Per-tracker image-clock motion. Predictions only choose candidate coverage;
    // they never become observations or authorize appearance learning.
    class MILMotion
    {
    public:
        void reset() { *this = MILMotion(); }
        void forgetVelocity()
        {
            velocity = direction = Point2f();
            uncertainty = radius = 0;
            observed = false;
            misses = 0;
        }

        bool begin(const double time, const bool timed, const double base, MILTrace* trace)
        {
            if (started && timed == usesTime && time <= currentTime)
                return false;
            if (started && timed != usesTime)
                reset();
            interval = started ? time - currentTime : (timed ? 1. / 30. : 1.);
            currentTime = time;
            usesTime = timed;
            started = true;
            const double maxAge = timed ? .5 : 10.;
            if (interval > maxAge || (observed && currentTime - observedTime > maxAge))
            {
                velocity = Point2f();
                uncertainty = 0;
                observed = false;
            }
            const double speed = norm(velocity);
            const double cap = std::max(base, std::min(2. * base, 50.));
            // Ordinary small motion already fits the base disk. Spend extra
            // candidates only after predicted displacement/uncertainty uses a
            // quarter of that margin, or reliable observations are missing.
            const double extra = std::max(0., (speed + uncertainty) * interval - base * .25);
            const double desired = std::min(cap, base + extra + std::min(misses, 4) * 2.);
            // Expand immediately, contract by no more than 2 pixels per update.
            radius = std::max(desired, std::max(base, radius - 2.));
            direction = misses >= 2 ? Point2f() : velocity;
            if (trace)
            {
                trace->imageTime = time;
                trace->timed = timed;
                trace->motionInterval = interval;
                trace->motionSpeed = speed;
                trace->motionUncertainty = uncertainty;
                trace->detectionRadius = radius;
                trace->motionDirection = direction;
            }
            // Until an actual observation succeeds, count this call as uncertain.
            misses = std::min(misses + 1, 4);
            return true;
        }

        void observe(const Rect& box, const bool reliable)
        {
            if (!reliable)
                return;
            const Point2f point(static_cast<float>(box.x), static_cast<float>(box.y));
            if (observed)
            {
                const double dt = currentTime - observedTime;
                if (dt >= (usesTime ? 1e-6 : 1.))
                {
                    const Point2f measured = (point - lastPoint) * static_cast<float>(1. / dt);
                    // Uncertainty reacts to reversal/acceleration; signed velocity
                    // filters localization noise without locking a direction.
                    uncertainty = .5 * uncertainty + .5 * norm(measured - velocity);
                    velocity = velocity * .4f + measured * .6f;
                }
                else
                {
                    velocity = Point2f();
                    uncertainty = 0;
                }
            }
            lastPoint = point;
            observedTime = currentTime;
            observed = true;
            misses = 0;
        }

        double radius = 0;
        Point2f direction;

    private:
        Point2f velocity, lastPoint;
        double currentTime = 0, observedTime = 0, interval = 0, uncertainty = 0;
        bool started = false, usesTime = false, observed = false;
        int misses = 0;
    };

    // Native identity verifier. The immutable seed defines the selected framing;
    // a recently verified patch tolerates modest appearance changes during local
    // tracking. Neither is updated while lost. All state belongs to one tracker.
    class MILRecovery
    {
    public:
        void init(const Mat& image, const Rect& box)
        {
            prepare(image);
            plane(box).copyTo(seed);
            seed.copyTo(recent);
            Scalar mean, deviation;
            meanStdDev(seed, mean, deviation);
            textured = deviation[0] > 1e-6;
            seedMean = recentMean = mean[0];
            seedEnergy = recentEnergy = deviation[0] * deviation[0] * seed.total();
            recentDistinct = false;
            frameSize = image.size();
            trusted = provisional = pending = box;
            lostFrames = confirmations = weakFrames = agreements = 0;
            suspect = false;
            historyCount = historyNext = historyGood = 0;
            historyEligible = historyNovel = false;
            reliableMotion = false;
            fallbackReference = -1;
            recoverySecondary = 1;
            // Two bounded, owning buffers. No image allocation on promotion.
            for (int i = 0; i < 2; ++i)
                history[i].create(seed.size(), seed.type());
            // An integer image pyramid limits global search cost without changing
            // the original-resolution template used for final box alignment.
            stride = std::max(1, (std::max(image.cols, image.rows) + 191) / 192);
            resize(seed, smallSeed, Size(std::max(2, box.width / stride),
                                         std::max(2, box.height / stride)), 0, 0, INTER_AREA);
            meanStdDev(smallSeed, mean, deviation);
            smallMean = mean[0];
            smallEnergy = deviation[0] * deviation[0] * smallSeed.total();
            for (int i = 0; i < 2; ++i)
                smallHistory[i].create(smallSeed.size(), smallSeed.type());
        }

        void prepare(const Mat& image)
        {
            if (image.channels() == 1)
                image.convertTo(plane, CV_32F);
            else
            {
                extractChannel(image, channel, 0);
                channel.convertTo(plane, CV_32F);
            }
            integral(plane, sums, squares, CV_64F, CV_64F);
        }

        bool enabled() const { return textured; }
        bool lost() const { return lostFrames != 0; }
        bool sameSize(const Mat& image) const { return image.size() == frameSize; }
        const Rect& lastTrusted() const { return trusted; }
        bool motionReliable() const { return reliableMotion; }

        void traceState(MILTrace& trace, const bool before) const
        {
            if (before)
            {
                trace.weakBefore = weakFrames;
                trace.lostBefore = lostFrames;
                trace.confirmsBefore = confirmations;
                trace.suspectBefore = suspect;
                trace.agreementsBefore = agreements;
                trace.trustedBefore = trusted;
            }
            trace.weakAfter = weakFrames;
            trace.lostAfter = lostFrames;
            trace.confirmsAfter = confirmations;
            trace.suspectAfter = suspect;
            trace.agreementsAfter = agreements;
            trace.trustedAfter = trusted;
            trace.provisional = provisional;
            trace.verifierEnabled = textured;
            trace.recentDistinct = recentDistinct;
            trace.protectedCount = seed.empty() ? 0 : historyCount + 1;
            trace.protectedStreak = historyGood;
        }

        // Localization and learning are separate. Suspect observations may move
        // the sampler, but cannot move the recovery anchor or replace appearance.
        // Three consecutive supported observations permit learning again. Missing
        // observations reset that streak and retain the existing recovery policy.
        bool verify(const Rect& proposed, const float radius, Rect& refined, bool& train,
                    MILTrace* trace = nullptr, const bool advanceHistory = true)
        {
            const int fineRadius = std::max(4, std::min(12, cvRound(radius * .5f)));
            const double correctionLimit = std::max(1., std::min(3., radius * .12));
            const bool validProposal = proposed.size() == seed.size() &&
                                       (proposed & Rect(Point(), plane.size())) == proposed;
            const double proposedScore = validProposal ? scoreAt(plane, recent, sums, squares,
                                                                 proposed.tl(), recentMean, recentEnergy) : -1.;
            double seedProposed = -1.;
            bool seedScored = false;
            bool triedProtected = false;
            train = false;
            if (advanceHistory)
            {
                historyEligible = historyNovel = false;
                reliableMotion = false;
            }
            for (int attempt = 0; attempt < 2; ++attempt)
            {
                double best = -1, second = -1;
                Rect peak;
                const Rect center = attempt == 0 ? proposed : trusted;
                const int searchRadius = attempt == 0 ? fineRadius : cvRound(radius);
                const bool located = search(plane, recent, center, searchRadius, peak, best, second,
                                            recentMean, recentEnergy);
                if (trace)
                {
                    trace->localSearched[attempt] = 1;
                    trace->localScore[attempt] = best;
                    trace->localSecond[attempt] = second;
                    trace->proposalScore[attempt] = proposedScore;
                    if (located)
                        trace->localBest[attempt] = peak;
                }
                if (!located || best < (attempt == 0 ? .45 : .65))
                {
                    // Try a bounded protected appearance before the expensive
                    // fallback around an increasingly old trusted position.
                    if (attempt == 0 && validProposal)
                    {
                        triedProtected = true;
                        if (verifyProtectedProposal(proposed, fineRadius, refined, train, trace, advanceHistory))
                            return true;
                    }
                    continue;
                }
                const double correction = norm(peak.tl() - proposed.tl());
                const bool needsSeed = !validProposal || peak != proposed;
                double seedBest = -1.;
                if (needsSeed || trace)
                {
                    if (!seedScored && validProposal)
                    {
                        seedProposed = scoreAt(plane, seed, sums, squares, proposed.tl(), seedMean, seedEnergy);
                        seedScored = true;
                    }
                    seedBest = scoreAt(plane, seed, sums, squares, peak.tl(), seedMean, seedEnergy);
                }
                MILLocalChoice choice = chooseMILLocalPosition(proposedScore, best, seedProposed,
                    seedBest, correction, correctionLimit, validProposal);
                // Protect every proposed correction, including the small shifts
                // that can otherwise be learned repeatedly as a moving target.
                if (choice.accepted && !choice.keepProposal && validProposal &&
                    (proposedScore >= .35 || seedProposed >= .45) &&
                    correctionDisagrees(proposed, peak, seedProposed, seedBest, trace))
                    choice = {true, true, true, "protected_proposal"};
                if (trace)
                {
                    trace->localDecision = choice.reason;
                    trace->correctionDistance = correction;
                    trace->correctionLimit = correctionLimit;
                    trace->seedProposed = seedProposed;
                    trace->seedBest = seedBest;
                }
                if (!choice.accepted)
                    continue;
                refined = choice.keepProposal ? proposed : peak;
                const double acceptedScore = choice.keepProposal ? proposedScore : best;
                if (advanceHistory)
                {
                    provisional = refined;
                    weakFrames = 0;
                    const bool anchorDisagrees = !choice.disagreement && acceptedScore >= milLearningMinNcc &&
                                                  learningDisagrees(refined, trace);
                    if (choice.disagreement || acceptedScore < milLearningMinNcc || anchorDisagrees)
                        suspendLearning();
                    else if (suspect)
                        agreements = std::min(agreements + 1, milLearningResumeObservations);
                    train = !suspect || agreements >= milLearningResumeObservations;
                    // A strong, unambiguous seed-supported correction is an observed
                    // location even while classifier disagreement keeps learning
                    // frozen. Do not starve motion of those verified measurements.
                    reliableMotion = (!choice.disagreement && !anchorDisagrees && acceptedScore >= .65) ||
                        (!choice.keepProposal && choice.disagreement && seedBest >= .80 && best - second >= .10);
                    fallbackReference = -1;
                }
                if (trace)
                {
                    trace->localAttempt = attempt;
                    trace->proposalKept = choice.keepProposal;
                    trace->accepted = refined;
                    trace->acceptedScore = acceptedScore;
                    trace->seedAccepted = choice.keepProposal ? seedProposed : seedBest;
                    trace->trainRequested = train;
                }
                return true;
            }
            if (!triedProtected && validProposal && verifyProtectedProposal(proposed, fineRadius, refined, train, trace, advanceHistory))
                return true;
            if (advanceHistory)
            {
                suspendLearning();
                weakFrames = std::min(weakFrames + 1, 3);
            }
            return false;
        }

        void suspendLearning()
        {
            suspect = true;
            agreements = historyGood = 0;
            historyEligible = historyNovel = false;
            fallbackReference = -1;
        }

        // Called only after classifier training succeeds, using the same prepared
        // frame and accepted box. A failed training attempt cannot promote either
        // the recent template or the confirmed recovery anchor.
        void learned(const Rect& box, MILTrace* trace)
        {
            rememberRecent(box);
            if (historyEligible)
            {
                historyGood = std::min(historyGood + 1, 12);
                if (historyGood >= 12 && historyNovel)
                {
                    plane(box).copyTo(history[historyNext]);
                    Scalar mean, deviation;
                    meanStdDev(history[historyNext], mean, deviation);
                    historyMean[historyNext] = mean[0];
                    historyEnergy[historyNext] = deviation[0] * deviation[0] * seed.total();
                    resize(history[historyNext], smallHistory[historyNext], smallSeed.size(), 0, 0, INTER_AREA);
                    meanStdDev(smallHistory[historyNext], mean, deviation);
                    smallHistoryMean[historyNext] = mean[0];
                    smallHistoryEnergy[historyNext] = deviation[0] * deviation[0] * smallSeed.total();
                    if (trace)
                    {
                        trace->historyUpdated = true;
                        trace->historySlot = historyNext + 1;
                    }
                    historyCount = std::min(historyCount + 1, 2);
                    historyNext = (historyNext + 1) % 2;
                    historyGood = 0;
                }
            }
            else
                historyGood = 0;
            historyEligible = historyNovel = false;
            trusted = box;
            suspect = false;
            agreements = 0;
            if (trace)
                trace->recentUpdated = true;
        }

        bool needsRecovery() const { return weakFrames >= 3; }

        // Search 2R, then 4R, then globally; a candidate stays provisional until
        // three successive visible observations agree. A miss never changes the
        // caller's box or MIL's model. Repeated lookalikes remain ambiguous.
        bool recover(const float radius, Rect& result, MILTrace* trace = nullptr)
        {
            lostFrames = std::min(lostFrames + 1, 1000000);
            if (trace)
            {
                trace->phase = lostFrames <= 2 ? "recovery_local" : "recovery_global";
                trace->reason = "recovery_no_match";
            }
            if (lostFrames > 2)
            {
                resize(plane, smallPlane,
                       Size(std::max(2, plane.cols / stride), std::max(2, plane.rows / stride)),
                       0, 0, INTER_AREA);
                integral(smallPlane, smallSums, smallSquares, CV_64F, CV_64F);
            }
            if (lostFrames == 1 && recentDistinct)
            {
                // Freeze the last trusted appearance for the entire lost interval.
                // This buffer is reused, and no failed candidate can update it.
                resize(recent, smallRecent, smallSeed.size(), 0, 0, INTER_AREA);
                Scalar mean, deviation;
                meanStdDev(smallRecent, mean, deviation);
                smallRecentMean = mean[0];
                smallRecentEnergy = deviation[0] * deviation[0] * smallRecent.total();
            }
            if (lostFrames == 1)
            {
                // Preserve seed/recent priority and its recovery latency. Only
                // two references are searched per call. Failed global attempts
                // rotate the secondary; successful confirmations keep it pinned.
                recoverySecondary = !recentDistinct && historyCount ? 2 : 1;
            }
            Rect candidate;
            bool found = false;
            for (int attempt = 0; attempt < (recentDistinct || historyCount ? 2 : 1); ++attempt)
            {
                const int referenceIndex = attempt == 0 ? 0 : recoverySecondary;
                double best = -1, second = -1;
                const bool original = referenceIndex == 0;
                const int h = referenceIndex - 2;
                const bool retained = h >= 0;
                const bool located = searchRecoveryReference(retained ? history[h] : (original ? seed : recent),
                                             retained ? smallHistory[h] : (original ? smallSeed : smallRecent),
                                             retained ? historyMean[h] : (original ? seedMean : recentMean),
                                             retained ? historyEnergy[h] : (original ? seedEnergy : recentEnergy),
                                             retained ? smallHistoryMean[h] : (original ? smallMean : smallRecentMean),
                                             retained ? smallHistoryEnergy[h] : (original ? smallEnergy : smallRecentEnergy),
                                             radius, candidate, best, second);
                if (trace)
                {
                    trace->recoverySearched[referenceIndex] = 1;
                    trace->recoveryScore[referenceIndex] = best;
                    trace->recoverySecond[referenceIndex] = second;
                    if (located)
                        trace->recoveryCandidate = candidate;
                }
                if (!located || best < .80)
                    continue;
                // An ambiguous original match must not be resolved by a changed
                // recent patch; neither reference can waive the identity margin.
                if (best - second < .10)
                {
                    if (trace)
                        trace->reason = "recovery_ambiguous";
                    break;
                }
                found = true;
                if (trace)
                    trace->recoveryReference = referenceIndex;
                break;
            }
            if (!found)
            {
                confirmations = 0;
                if (lostFrames > 2 && historyCount)
                {
                    recoverySecondary = recoverySecondary % (historyCount + 1) + 1;
                    if (!recentDistinct && recoverySecondary == 1)
                        recoverySecondary = 2;
                }
                return false;
            }
            const double movement = norm(candidate.tl() - pending.tl());
            const double allowance = std::max(static_cast<double>(radius) * 2., static_cast<double>(std::max(seed.cols, seed.rows)));
            if (trace)
            {
                trace->recoveryMovement = movement;
                trace->recoveryAllowance = allowance;
                trace->reason = "recovery_confirming";
            }
            confirmations = confirmations > 0 && movement <= allowance ? confirmations + 1 : 1;
            pending = candidate;
            if (confirmations < 3)
                return false;
            result = candidate;
            if (trace)
            {
                trace->accepted = candidate;
                trace->seedAccepted = scoreAt(plane, seed, sums, squares, candidate.tl(), seedMean, seedEnergy);
            }
            return true;
        }

        void recovered(const Rect& box)
        {
            rememberRecent(box);
            trusted = provisional = pending = box;
            lostFrames = confirmations = weakFrames = agreements = historyGood = 0;
            suspect = false;
            historyEligible = historyNovel = false;
            reliableMotion = false;
            fallbackReference = -1;
        }

    private:
        bool verifyProtectedProposal(const Rect& proposed, const int radius, Rect& refined, bool& train,
                                     MILTrace* trace, const bool advanceHistory)
        {
            int reference = -1;
            double best = -1.;
            for (int i = 0; i <= historyCount; ++i)
            {
                const double score = protectedScore(i, proposed.tl());
                if (trace) trace->fallbackScores[i] = score;
                if (score > best) { best = score; reference = i; }
            }
            if (trace) trace->fallbackReference = reference;
            if (best < .55)
                return false;
            Rect peak;
            double nearby = -1., second = -1.;
            const bool located = search(plane, reference == 0 ? seed : history[reference - 1],
                proposed, radius, peak, nearby, second,
                reference == 0 ? seedMean : historyMean[reference - 1],
                reference == 0 ? seedEnergy : historyEnergy[reference - 1]);
            if (trace)
            {
                trace->fallbackBest = nearby;
                trace->fallbackSecond = second;
            }
            // Rescue the existing MIL measurement only; do not jump to a new
            // template peak or let a weakly framed match establish identity.
            if (!located || nearby > best + .08 || nearby - second < .10)
                return false;
            const bool disagrees = learningDisagrees(proposed, trace, advanceHistory);
            const bool strong = best >= .70 && !disagrees;
            refined = proposed;
            if (advanceHistory)
            {
                if (!suspect || fallbackReference != reference)
                    agreements = 0;
                suspect = true;
                fallbackReference = reference;
                agreements = strong ? std::min(agreements + 1, milLearningResumeObservations) : 0;
                train = agreements >= milLearningResumeObservations;
                if (!train)
                {
                    historyGood = 0;
                    historyEligible = historyNovel = false;
                }
                reliableMotion = best >= .65 && !disagrees;
                provisional = proposed;
                weakFrames = 0;
            }
            if (trace)
            {
                trace->localDecision = "protected_fallback";
                trace->proposalKept = true;
                trace->accepted = proposed;
                trace->acceptedScore = scoreAt(plane, recent, sums, squares, proposed.tl(), recentMean, recentEnergy);
                trace->seedAccepted = trace->fallbackScores[0];
                trace->trainRequested = train;
            }
            return true;
        }

        double protectedScore(const int reference, const Point point) const
        {
            return reference == 0 ? scoreAt(plane, seed, sums, squares, point, seedMean, seedEnergy) :
                scoreAt(plane, history[reference - 1], sums, squares, point,
                        historyMean[reference - 1], historyEnergy[reference - 1]);
        }

        bool correctionDisagrees(const Rect& proposed, const Rect& corrected,
                                  const double seedProposed, const double seedCorrected, MILTrace* trace) const
        {
            for (int i = 0; i <= historyCount; ++i)
            {
                const double p = i == 0 ? seedProposed : protectedScore(i, proposed.tl());
                const double c = i == 0 ? seedCorrected : protectedScore(i, corrected.tl());
                if (protectedMILCorrectionDisagrees(p, c))
                {
                    if (trace)
                    {
                        trace->guardVeto = true;
                        trace->guardReference = i;
                        trace->guardProposed = p;
                        trace->guardCandidate = c;
                    }
                    return true;
                }
            }
            return false;
        }

        // Eight bounded probes around the accepted location, in native input
        // pixels. This checks framing, not distance from any old image position.
        // Only the best supported reference is probed on ordinary observations.
        double probeProtected(const int reference, const Rect& box, const double centerScore,
                              Point& offset) const
        {
            double best = centerScore;
            offset = Point();
            const Point offsets[] = {Point(-1, 0), Point(1, 0), Point(0, -1), Point(0, 1),
                                     Point(-2, 0), Point(2, 0), Point(0, -2), Point(0, 2)};
            for (const Point delta : offsets)
            {
                const Rect candidate(box.tl() + delta, box.size());
                if ((candidate & Rect(Point(), plane.size())) != candidate)
                    continue;
                const double score = protectedScore(reference, candidate.tl());
                if (score > best)
                {
                    best = score;
                    offset = delta;
                }
            }
            return best;
        }

        bool learningDisagrees(const Rect& box, MILTrace* trace, const bool advanceHistory = true)
        {
            double bestCenter = -1., support = -1.;
            int reference = 0, supportingReference = -1;
            for (int i = 0; i <= historyCount; ++i)
            {
                const double score = protectedScore(i, box.tl());
                if (score > bestCenter)
                {
                    bestCenter = score;
                    reference = i;
                }
                // A slot can never authorize its own replacement. Seed and the
                // other retained appearance must supply promotion evidence.
                if (i != historyNext + 1 && score > support)
                {
                    support = score;
                    supportingReference = i;
                }
            }
            if (trace)
            {
                trace->anchorReference = reference;
                trace->anchorScore = bestCenter;
            }
            if (bestCenter < .25)
                return false; // Unknown protected appearance is not proof of loss.
            Point offset;
            const double best = probeProtected(reference, box, bestCenter, offset);
            const bool disagrees = protectedMILLearningDisagrees(bestCenter, best, offset);
            if (trace)
            {
                trace->anchorBest = best;
                trace->anchorOffset = offset;
                trace->anchorDisagrees = disagrees;
            }
            if (disagrees)
                return true;
            if (!advanceHistory)
                return false; // Localization-only calls cannot supply appearance-promotion evidence.
            historyEligible = support >= .65;
            historyNovel = bestCenter < .95;
            if (historyEligible && historyNovel && historyGood >= 11)
            {
                // Before copying a new keyframe, ensure the retained reference
                // prefers its framing too, even if a retiring slot matched best.
                Point supportOffset;
                const double supportBest = supportingReference == reference ? best :
                    probeProtected(supportingReference, box, support, supportOffset);
                historyEligible = supportBest <= support + .02;
            }
            return false;
        }

        bool searchRecoveryReference(const Mat& reference, const Mat& smallReference,
                                     const double referenceMean, const double referenceEnergy,
                                     const double smallReferenceMean, const double smallReferenceEnergy,
                                     const float radius, Rect& candidate, double& best, double& second)
        {
            bool found = false;
            if (lostFrames <= 2)
            {
                const Rect& center = confirmations ? pending : trusted;
                found = search(plane, reference, center, cvRound(radius * (lostFrames == 1 ? 2 : 4)),
                               candidate, best, second, referenceMean, referenceEnergy);
            }
            else
            {
                if (smallPlane.cols >= smallReference.cols && smallPlane.rows >= smallReference.rows)
                {
                    coarseScores.create(smallPlane.rows - smallReference.rows + 1,
                                        smallPlane.cols - smallReference.cols + 1, CV_32F);
                    for (int y = 0; y < coarseScores.rows; ++y)
                    {
                        auto* row = coarseScores.ptr<float>(y);
                        for (int x = 0; x < coarseScores.cols; ++x)
                            row[x] = static_cast<float>(scoreAt(smallPlane, smallReference, smallSums,
                                                                smallSquares, Point(x, y), smallReferenceMean, smallReferenceEnergy));
                    }
                    // Refine three spatially distinct coarse peaks. Suppression is
                    // on scratch scores, never on image/seed storage.
                    for (int i = 0; i < 3; ++i)
                    {
                        double score;
                        Point point;
                        minMaxLoc(coarseScores, nullptr, &score, nullptr, &point);
                        if (!std::isfinite(score) || score < .25)
                            break;
                        Rect coarse(cvRound(point.x * static_cast<double>(plane.cols) / smallPlane.cols),
                                    cvRound(point.y * static_cast<double>(plane.rows) / smallPlane.rows),
                                    reference.cols, reference.rows);
                        Rect fine;
                        double fineBest = -1, fineSecond = -1;
                        if (search(
                            plane,
                            reference,
                            coarse,
                            stride * 2 + 2,
                            fine,
                            fineBest,
                            fineSecond,
                            referenceMean,
                            referenceEnergy
                            ))
                        {
                            if (!found || separated(candidate.tl(), fine.tl()))
                            {
                                if (fineBest > best)
                                {
                                    second = std::max(best, fineSecond);
                                    best = fineBest;
                                    candidate = fine;
                                    found = true;
                                }
                                else
                                    second = std::max(second, fineBest);
                            }
                        }
                        const int sx = std::max(1, smallReference.cols / 2);
                        const int sy = std::max(1, smallReference.rows / 2);
                        const Rect suppression = Rect(point.x - sx, point.y - sy, 2 * sx + 1, 2 * sy + 1)
                                                 & Rect(0, 0, coarseScores.cols, coarseScores.rows);
                        coarseScores(suppression).setTo(-1);
                    }
                }
            }
            return found;
        }

        bool separated(const Point a, const Point b) const
        {
            return std::abs(a.x - b.x) > std::max(2, seed.cols / 2) ||
                   std::abs(a.y - b.y) > std::max(2, seed.rows / 2);
        }

        void rememberRecent(const Rect& box)
        {
            plane(box).copyTo(recent);
            Scalar mean, deviation;
            meanStdDev(recent, mean, deviation);
            recentMean = mean[0];
            recentEnergy = deviation[0] * deviation[0] * recent.total();
            recentDistinct = scoreAt(plane, seed, sums, squares, box.tl(), seedMean, seedEnergy) < .98;
        }

        static double areaSum(const Mat& integralImage, const Rect& box)
        {
            const auto* top = integralImage.ptr<double>(box.y);
            const auto* bottom = integralImage.ptr<double>(box.y + box.height);
            return bottom[box.x + box.width] - bottom[box.x] - top[box.x + box.width] + top[box.x];
        }

        // Reuse image integrals and SIMD dot products instead of matchTemplate's
        // per-call DFT/integral workspaces. No heap allocation per candidate.
        static double scoreAt(const Mat& image, const Mat& reference, const Mat& sumImage,
                              const Mat& squareImage, const Point point, const double mean, const double energy)
        {
            const Rect box(point, reference.size());
            const double total = areaSum(sumImage, box);
            const double squared = areaSum(squareImage, box);
            const double variance = std::max(0., squared - total * total / reference.total());
            // Integral/dot cancellation on a uniform float region can leave a
            // tiny positive variance and an apparent NCC of 1. Reject numerical
            // noise relative to signal energy before normalization. In 8-bit
            // image units this floor is far below one level of real contrast.
            if (variance <= std::max(1e-12, squared * 1e-10) ||
                energy <= std::max(1e-12, (energy + mean * mean * reference.total()) * 1e-10))
                return -1.;
            const double denominator = std::sqrt(variance * energy);
            if (denominator <= 1e-12)
                return -1.;
            const double value = (image(box).dot(reference) - total * mean) / denominator;
            return std::isfinite(value) ? std::max(-1., std::min(1., value)) : -1.;
        }

        bool search(const Mat& image, const Mat& reference, const Rect& center, int radius,
                    Rect& result, double& best, double& second,
                    const double referenceMean, const double referenceEnergy)
        {
            // Keep the two-pixel far-edge margin required by the native sampler.
            const int left = std::max(0, center.x - radius);
            const int top = std::max(0, center.y - radius);
            const int right = std::min(image.cols - reference.cols - 2, center.x + radius);
            const int bottom = std::min(image.rows - reference.rows - 2, center.y + radius);
            if (right < left || bottom < top)
                return false;
            const int rows = bottom - top + 1, cols = right - left + 1;
            if (scores.rows < rows || scores.cols < cols)
                scores.create(std::max(rows, scores.rows), std::max(cols, scores.cols), CV_32F);
            Point peak;
            best = -1.;
            for (int y = 0; y < rows; ++y)
            {
                auto* row = scores.ptr<float>(y);
                for (int x = 0; x < cols; ++x)
                {
                    const double value = scoreAt(image, reference, sums, squares,
                                                 Point(left + x, top + y), referenceMean, referenceEnergy);
                    row[x] = static_cast<float>(value);
                    if (value > best) { best = value; peak = Point(x, y); }
                }
            }
            result = Rect(left + peak.x, top + peak.y, reference.cols, reference.rows);
            second = -1.;
            for (int y = 0; y < rows; ++y)
            {
                const float* row = scores.ptr<float>(y);
                for (int x = 0; x < cols; ++x)
                    if (separated(Point(x, y), peak))
                        second = std::max(second, static_cast<double>(row[x]));
            }
            return true;
        }

        Mat plane, channel, seed, recent, smallSeed, smallRecent, smallPlane;
        Mat history[2];
        Mat smallHistory[2];
        double smallHistoryMean[2] = {}, smallHistoryEnergy[2] = {};
        double historyMean[2] = {}, historyEnergy[2] = {};
        int historyCount = 0, historyNext = 0, historyGood = 0;
        bool historyEligible = false, historyNovel = false;
        bool reliableMotion = false;
        int fallbackReference = -1, recoverySecondary = 1;
        Mat scores, coarseScores, sums, squares, smallSums, smallSquares;
        double seedMean = 0, seedEnergy = 0, recentMean = 0, recentEnergy = 0;
        double smallMean = 0, smallEnergy = 0;
        double smallRecentMean = 0, smallRecentEnergy = 0;
        Rect trusted, provisional, pending;
        Size frameSize;
        bool textured = false;
        bool recentDistinct = false;
        bool suspect = false;
        int agreements = 0;
        int stride = 1;
        int lostFrames = 0;
        int confirmations = 0;
        int weakFrames = 0;
    };

    class MILTraceScope
    {
    public:
        MILTraceScope(const unsigned long long tracker, const unsigned long long generation,
                      const unsigned long long update, const char* event, const float radius,
                      const Rect& box, const MILRecovery& recovery)
            : enabled_(milTraceEnabled()), recovery_(recovery)
        {
            if (!enabled_)
                return;
            trace_ = MILTrace{};
            trace_.tracker = tracker;
            trace_.generation = generation;
            trace_.update = update;
            trace_.event = event;
            trace_.phase = "validation";
            trace_.reason = "exception";
            trace_.localDecision = "not_evaluated";
            trace_.radius = radius;
            trace_.startNs = milTraceTimeNs();
            trace_.before = trace_.output = box;
            trace_.localAttempt = trace_.recoveryReference = -1;
            trace_.guardReference = trace_.anchorReference = trace_.historySlot = -1;
            trace_.fallbackReference = -1;
            const double missing = std::numeric_limits<double>::quiet_NaN();
            trace_.seedProposed = trace_.seedBest = trace_.seedAccepted = trace_.acceptedScore = missing;
            trace_.milBest = trace_.milSecond = missing;
            trace_.recoveryMovement = trace_.recoveryAllowance = missing;
            trace_.correctionDistance = trace_.correctionLimit = missing;
            trace_.guardProposed = trace_.guardCandidate = trace_.anchorScore = trace_.anchorBest = missing;
            trace_.imageTime = trace_.motionInterval = trace_.motionSpeed = trace_.motionUncertainty = missing;
            trace_.fallbackBest = trace_.fallbackSecond = missing;
            trace_.detectionRadius = radius;
            for (int i = 0; i < 3; ++i)
                trace_.fallbackScores[i] = missing;
            for (int i = 0; i < 4; ++i)
                trace_.recoveryScore[i] = trace_.recoverySecond[i] = missing;
            for (int i = 0; i < 2; ++i)
            {
                trace_.localScore[i] = trace_.localSecond[i] = trace_.proposalScore[i] = missing;
                trace_.recoveryScore[i] = trace_.recoverySecond[i] = missing;
            }
            recovery_.traceState(trace_, true);
        }

        ~MILTraceScope() noexcept
        {
            if (!enabled_)
                return;
            if (std::uncaught_exception())
            {
                trace_.reason = "exception";
                trace_.found = false;
            }
            recovery_.traceState(trace_, false);
            emitMILTrace(trace_);
        }

        MILTrace* get() { return enabled_ ? &trace_ : nullptr; }

        bool finish(const bool found, const char* reason, const Rect& output)
        {
            if (enabled_)
            {
                trace_.found = found;
                if (reason)
                    trace_.reason = reason;
                trace_.output = output;
            }
            return found;
        }

    private:
        MILTrace trace_;
        bool enabled_;
        const MILRecovery& recovery_;
    };
}

namespace {
    class TrackerMILImpl CV_FINAL : public TrackerMIL
    {
    public:
        explicit TrackerMILImpl(const Params& parameters);

        void init(InputArray image, const Rect& boundingBox) CV_OVERRIDE;
        void initWithTimestamp(InputArray image, const Rect& boundingBox, double imageTimeSeconds) CV_OVERRIDE;
        bool update(InputArray image, Rect& boundingBox) CV_OVERRIDE;
        bool updateWithTimestamp(InputArray image, Rect& boundingBox, double imageTimeSeconds) CV_OVERRIDE;

        void compute_integral(const Mat& img, Mat& ii_img);

        Params params;

        Ptr<TrackerMILModel> model;
        Ptr<TrackerSampler> sampler;
        Ptr<TrackerFeatureSet> featureSet;

    private:
        Mat acquireIntegral(int rows, int cols);
        bool recover(const Mat& input, Rect& boundingBox, MILTrace* trace = nullptr);
        MILRecovery recovery;
        MILMotion motion;
        bool updateFrame(InputArray image, Rect& boundingBox, double imageTime, bool timed);
        const unsigned long long traceId = nextMILTraceId.fetch_add(1, std::memory_order_relaxed);
        unsigned long long traceGeneration = 0;
        unsigned long long traceUpdate = 0;

        /* Per-instance scratch for the update pipeline (never shared between
        * tracker objects). Every buffer is reused only while this tracker is its
        * sole owner; capacities follow the largest frame/sample count seen and do
        * not grow with the number of processed frames. */

        // Integral images. Sample ROIs (held by the sampler, the model and the
        // sample lists below) keep the previous frame's block busy, so a frame
        // always integrates into a block nobody references.
        std::vector<Mat> integralPool;
        Mat channelScratch;   // 8U channel-0 plane (exact fast path)
        Mat fullIntegral;     // multi-channel integral (general path)

        std::vector<Mat> posSamples;
        std::vector<Mat> negSamples;
        std::vector<Mat> posResponse;
        ConfidenceMap detectionMap;
    };
}

TrackerMILImpl::TrackerMILImpl(const Params& parameters)
    : params(parameters)
{
    // nothing
}

/* Returns `block(0,0,cols,rows)` of a block of the requested type that only
 * `block` owns, (re)allocating when it is too small, of another type, or still
 * referenced elsewhere (the old storage then stays with its other owners). */
static Mat reuseBlock(Mat& block, const int rows, const int cols, const int type)
{
    const bool exclusive = block.u && CV_XADD(&block.u->refcount, 0) == 1;
    if (!(exclusive && block.type() == type && block.rows >= rows && block.cols >= cols))
    {
        int capRows = rows, capCols = cols;
        if (exclusive && block.type() == type)
        {
            capRows = std::max(capRows, block.rows);
            capCols = std::max(capCols, block.cols);
        }
        block.release();
        block.create(capRows, capCols, type);
    }
    return block(Rect(0, 0, cols, rows));
}

Mat TrackerMILImpl::acquireIntegral(const int rows, const int cols)
{
    constexpr size_t maxPooled = 3;  // current frame + previous frame's live samples + slack
    int fit = -1, idle = -1;
    for (size_t i = 0; i < integralPool.size(); i++)
    {
        const Mat& block = integralPool[i];
        if (!block.u || CV_XADD(&block.u->refcount, 0) != 1)
            continue;  // previous samples still view this block
        if (block.rows >= rows && block.cols >= cols)
        {
            fit = static_cast<int>(i);
            break;
        }
        if (idle < 0)
            idle = static_cast<int>(i);
    }
    if (fit >= 0)
        return reuseBlock(integralPool[fit], rows, cols, CV_32FC1);
    if (idle >= 0)
        return reuseBlock(integralPool[idle], rows, cols, CV_32FC1);
    Mat block;
    Mat view = reuseBlock(block, rows, cols, CV_32FC1);
    if (integralPool.size() < maxPooled)
        integralPool.push_back(block);
    return view;
}

void TrackerMILImpl::compute_integral(const Mat& img, Mat& ii_img)
{
    // Channel-0 integral image, bit-identical to channel 0 of
    // integral(img, ii, CV_32F) followed by split().
    //
    // The output is the top-left (rows+1)x(cols+1) view of a pooled block, so
    // sample ROI offsets reported by locateROI() are unchanged.
    Mat ii = acquireIntegral(img.rows + 1, img.cols + 1);
    const int cn = img.channels();
    if (cn == 1)
    {
        integral(img, ii, CV_32F);
    }
    else if (img.depth() == CV_8U && static_cast<uint64>(img.rows) * static_cast<uint64>(img.cols) * 255u <= static_cast<uint64>(1u << 24))
    {
        // Every partial sum is an integer <= 2^24 and hence exact in float,
        // whatever code path integral() takes for 1 or N channels, so
        // integrating only channel 0 gives the same bits with 1/cn of the work.
        Mat plane = reuseBlock(channelScratch, img.rows, img.cols, CV_8UC1);
        extractChannel(img, plane, 0);
        integral(plane, ii, CV_32F);
    }
    else
    {
        // Larger frames / other depths: partial sums can round, so keep the
        // original multi-channel arithmetic and copy channel 0 out of it.
        Mat full = reuseBlock(fullIntegral, img.rows + 1, img.cols + 1, CV_MAKETYPE(CV_32F, cn));
        integral(img, full, CV_32F);
        extractChannel(full, ii, 0);
    }
    ii_img = ii;
}

void TrackerMILImpl::init(InputArray image, const Rect& boundingBox)
{
    ++traceGeneration;
    traceUpdate = 0;
    MILTraceScope traceScope(traceId, traceGeneration, 0, "init", params.samplerSearchWinSize, boundingBox, recovery);
    MILTrace* trace = traceScope.get();
    const Mat input = image.getMat();
    if (trace)
        trace->inputSize = input.size();
    CV_Assert(!input.empty() && input.dims == 2 && (input.depth() == CV_8U || input.depth() == CV_32F));
    CV_Assert(boundingBox.x >= 0 && boundingBox.y >= 0 && boundingBox.width > 0 && boundingBox.height > 0 &&
              boundingBox.width < input.cols && boundingBox.height < input.rows &&
              boundingBox.x <= input.cols - boundingBox.width && boundingBox.y <= input.rows - boundingBox.height);
    // Haar generation retries random rectangles until a feature of area >= 9
    // fits. Detect impossible seeds rather than entering an unbounded loop.
    int64 maxArea = 0;
    for (int factor = 2; factor <= 3; ++factor)
    {
        maxArea = std::max(maxArea, static_cast<int64>((boundingBox.width - 1) / factor * factor) * (boundingBox.height - 1));
        maxArea = std::max(maxArea, static_cast<int64>((boundingBox.height - 1) / factor * factor) * (boundingBox.width - 1));
    }
    if (maxArea < 9)
        CV_Error(Error::StsBadArg, "MIL seed is too small for Haar features");
    CV_CheckGT(params.featureSetNumFeatures, 0, "MIL requires a positive feature count");
    CV_Assert(std::isfinite(params.samplerSearchWinSize) && params.samplerSearchWinSize > 0 &&
              params.samplerSearchWinSize <= 100000);
    // Failure after initialization starts invalidates the tracker. The Java
    // boundary propagates cv::Exception to the manager's drained rebuild path.
    model.release();
    motion.reset();
    if (trace)
    {
        trace->phase = "initialize";
        trace->trainRequested = true;
    }
    try
    {
        sampler = makePtr<TrackerSampler>();
        featureSet = makePtr<TrackerFeatureSet>();

        Mat intImage;
        compute_integral(image.getMat(), intImage);
        TrackerSamplerCSC::Params CSCparameters;
        CSCparameters.initInRad = params.samplerInitInRadius;
        CSCparameters.searchWinSize = params.samplerSearchWinSize;
        CSCparameters.initMaxNegNum = params.samplerInitMaxNegNum;
        CSCparameters.trackInPosRad = params.samplerTrackInRadius;
        CSCparameters.trackMaxPosNum = params.samplerTrackMaxPosNum;
        CSCparameters.trackMaxNegNum = params.samplerTrackMaxNegNum;

        const Ptr<TrackerSamplerAlgorithm> CSCSampler = makePtr<TrackerSamplerCSC>(CSCparameters);
        CV_Assert(sampler->addTrackerSamplerAlgorithm(CSCSampler));

        //or add CSC sampler with default parameters
        //sampler->addTrackerSamplerAlgorithm( "CSC" );

        //Positive sampling
        CSCSampler.staticCast<TrackerSamplerCSC>()->setMode(TrackerSamplerCSC::MODE_INIT_POS);
        sampler->sampling(intImage, boundingBox);
        posSamples = sampler->getSamples();

        //Negative sampling
        CSCSampler.staticCast<TrackerSamplerCSC>()->setMode(TrackerSamplerCSC::MODE_INIT_NEG);
        sampler->sampling(intImage, boundingBox);
        negSamples = sampler->getSamples();

        CV_Assert(!posSamples.empty());
        CV_Assert(!negSamples.empty());

        //compute HAAR features
        TrackerFeatureHAAR::Params HAARparameters;
        HAARparameters.numFeatures = params.featureSetNumFeatures;
        HAARparameters.rectSize = Size((int)boundingBox.width, (int)boundingBox.height);
        HAARparameters.isIntegral = true;
        Ptr<TrackerFeature> trackerFeature = makePtr<TrackerFeatureHAAR>(HAARparameters);
        featureSet->addTrackerFeature(trackerFeature);

        // Copying the Mat headers keeps the positive response alive (and the
        // response pool away from it) across the next extraction.
        featureSet->extraction(posSamples);
        posResponse = featureSet->getResponses();

        featureSet->extraction(negSamples);
        const std::vector<Mat>& negResponse = featureSet->getResponses();

        model = makePtr<TrackerMILModel>(boundingBox);
        Ptr<TrackerStateEstimatorMILBoosting> stateEstimator = makePtr<TrackerStateEstimatorMILBoosting>(params.featureSetNumFeatures);
        model->setTrackerStateEstimator(stateEstimator);

        //Run model estimation and update
        model->setMode(TrackerMILModel::MODE_POSITIVE, posSamples);
        model->modelEstimation(posResponse);
        model->setMode(TrackerMILModel::MODE_NEGATIVE, negSamples);
        model->modelEstimation(negResponse);
        model->modelUpdate();
        if (trace)
            trace->classifierTrained = true;

        posSamples.clear();
        negSamples.clear();
        posResponse.clear();
        recovery.init(input, boundingBox);
        if (trace)
        {
            trace->recentUpdated = true;
            trace->accepted = boundingBox;
        }
        traceScope.finish(true, "initialized", boundingBox);
    }
    catch (...)
    {
        model.release();
        sampler.release();
        featureSet.release();
        posSamples.clear();
        negSamples.clear();
        posResponse.clear();
        detectionMap.clear();
        throw;
    }
}

bool TrackerMILImpl::recover(const Mat& input, Rect& boundingBox, MILTrace* trace)
{
    Rect verified;
    if (!recovery.recover(params.samplerSearchWinSize, verified, trace))
        return false;

    // Build off to the side. A failed rebuild cannot partially replace the
    // existing classifier. Preserve the ORIGINAL seed verifier across recovery.
    if (trace)
    {
        trace->phase = "classifier_rebuild";
        trace->trainRequested = true;
    }
    TrackerMILImpl fresh(params);
    fresh.init(input, verified);
    if (trace)
        trace->classifierTrained = true;
    std::swap(model, fresh.model);
    std::swap(sampler, fresh.sampler);
    std::swap(featureSet, fresh.featureSet);
    integralPool.swap(fresh.integralPool);
    std::swap(channelScratch, fresh.channelScratch);
    std::swap(fullIntegral, fresh.fullIntegral);
    posSamples.swap(fresh.posSamples);
    negSamples.swap(fresh.negSamples);
    posResponse.swap(fresh.posResponse);
    detectionMap.swap(fresh.detectionMap);
    recovery.recovered(verified);
    motion.forgetVelocity(); // Preserve the image watermark across reacquisition.
    if (trace)
    {
        trace->recentUpdated = true;
        trace->rebuilt = true;
        trace->reason = "recovered";
    }
    boundingBox = verified;
    return true;
}

void TrackerMILImpl::initWithTimestamp(InputArray image, const Rect& boundingBox, const double imageTimeSeconds)
{
    CV_Assert(std::isfinite(imageTimeSeconds) && imageTimeSeconds >= 0);
    init(image, boundingBox);
    motion.begin(imageTimeSeconds, true, params.samplerSearchWinSize, nullptr);
    motion.forgetVelocity(); // Preserve the seed clock without inventing a motion observation.
}

bool TrackerMILImpl::update(InputArray image, Rect& boundingBox)
{
    return updateFrame(image, boundingBox, static_cast<double>(traceUpdate + 1), false);
}

bool TrackerMILImpl::updateWithTimestamp(InputArray image, Rect& boundingBox, const double imageTimeSeconds)
{
    return updateFrame(image, boundingBox, imageTimeSeconds, true);
}

bool TrackerMILImpl::updateFrame(InputArray image, Rect& boundingBox, const double imageTime, const bool timed)
{
    MILTraceScope traceScope(traceId, traceGeneration, ++traceUpdate, "update", params.samplerSearchWinSize, boundingBox, recovery);
    MILTrace* trace = traceScope.get();
    CV_Assert(model && sampler && featureSet);
    CV_Assert(std::isfinite(imageTime) && imageTime >= 0);
    const Mat input = image.getMat();
    if (trace)
        trace->inputSize = input.size();
    CV_Assert(!input.empty() && input.dims == 2 && (input.depth() == CV_8U || input.depth() == CV_32F));
    if (recovery.enabled() && !recovery.sameSize(input))
        return traceScope.finish(false, "frame_size_changed", boundingBox);
    // A stalled/backward clock does not prevent localization. Keep the last advancing
    // watermark and all learned evidence unchanged; never invent time or retrain these pixels.
    const bool advanceHistory = motion.begin(imageTime, timed, params.samplerSearchWinSize, trace);
    if (!advanceHistory && trace)
    {
        trace->imageTime = imageTime;
        trace->timed = timed;
        trace->motionInterval = 0;
        trace->detectionRadius = std::max<double>(params.samplerSearchWinSize, motion.radius);
        trace->motionDirection = Point2f();
    }
    if (recovery.enabled())
    {
        if (trace)
        {
            trace->before = recovery.lastTrusted();
            trace->phase = "prepare_appearance";
        }
        recovery.prepare(input);
        if (recovery.lost() && advanceHistory)
        {
            const bool found = recover(input, boundingBox, trace);
            return traceScope.finish(found, nullptr, boundingBox);
        }
    }
    if (trace)
        trace->phase = "mil_proposal";
    Mat intImage;
    compute_integral(image.getMat(), intImage);

    //get the last location [AAM] X(k-1)
    const Ptr<TrackerTargetState> lastLocation = model->getLastTargetState();
    const Rect lastBoundingBox(
        static_cast<int>(lastLocation->getTargetPosition().x),
        static_cast<int>(lastLocation->getTargetPosition().y),
        lastLocation->getTargetWidth(),
        lastLocation->getTargetHeight());
    if (trace)
        trace->before = lastBoundingBox; // JNI's output Rect starts empty on each call.

    //sampling new frame based on last location
    auto& samplers = sampler->getSamplers();
    CV_Assert(!samplers.empty());
    CV_Assert(samplers[0]);
    samplers[0].staticCast<TrackerSamplerCSC>()->setMode(TrackerSamplerCSC::MODE_DETECT);
    samplers[0].staticCast<TrackerSamplerCSC>()->setDetectionSearch(
        static_cast<float>(std::max<double>(params.samplerSearchWinSize, motion.radius)),
        advanceHistory ? motion.direction : Point2f());
    sampler->sampling(intImage, lastBoundingBox);
    // Borrowed: valid until the next sampler->sampling() call below, and only
    // used before it (the model takes its own copy in setMode()).
    const std::vector<Mat>& detectSamples = sampler->getSamples();
    if (detectSamples.empty())
        return traceScope.finish(false, "no_detection_samples", boundingBox);

    //extract features from new samples
    featureSet->extraction(detectSamples);
    {
        // Borrowed until the next extraction; the confidence-map states take
        // their own (reference-counted) column views of it.
        const std::vector<Mat>& response = featureSet->getResponses();

        //predict new location
        detectionMap.clear();
        model->setMode(TrackerMILModel::MODE_ESTIMATON, detectSamples);
        model->responseToConfidenceMap(response, detectionMap);
        model->getTrackerStateEstimator().staticCast<TrackerStateEstimatorMILBoosting>()->setCurrentConfidenceMap(detectionMap);
        // The estimator holds its own copy; drop this scratch list's references
        // (as the former local map did at scope exit) but keep its capacity.
        detectionMap.clear();
    }

    const Ptr<TrackerTargetState> currentState =
        model->getTrackerStateEstimator()->estimate(model->getConfidenceMaps());
    if (!currentState)
    {
        if (!recovery.enabled() || !advanceHistory)
            return traceScope.finish(false, "no_estimated_state", boundingBox);
        const bool found = recover(input, boundingBox, trace);
        return traceScope.finish(found, nullptr, boundingBox);
    }
    Rect candidate(
        static_cast<int>(currentState->getTargetPosition().x),
        static_cast<int>(currentState->getTargetPosition().y),
        currentState->getTargetWidth(),
        currentState->getTargetHeight());
    if (trace)
    {
        trace->proposed = candidate;
        trace->phase = "local_verify";
        const auto& values = model->getTrackerStateEstimator().staticCast<TrackerStateEstimatorMILBoosting>()
                                 ->diagnosticClassificationScores();
        trace->milCandidates = values.size();
        for (const float value : values)
        {
            if (!std::isfinite(value))
                ++trace->milNonfinite;
            else if (!std::isfinite(trace->milBest) || value > trace->milBest)
            {
                trace->milSecond = trace->milBest;
                trace->milBest = value;
            }
            else if (!std::isfinite(trace->milSecond) || value > trace->milSecond)
                trace->milSecond = value;
        }
    }
    bool train = advanceHistory;
    if (recovery.enabled())
    {
        Rect refined;
        if (!recovery.verify(candidate, params.samplerSearchWinSize, refined, train, trace, advanceHistory))
        {
            if (!advanceHistory || !recovery.needsRecovery())
                return traceScope.finish(false, advanceHistory ? "local_rejected" : "non_advancing_no_match", boundingBox);
            const bool found = recover(input, boundingBox, trace);
            return traceScope.finish(found, nullptr, boundingBox);
        }
        candidate = refined;
        currentState->setTargetPosition(candidate.tl());
    }
    model->commitVerifiedState(currentState);
    boundingBox = candidate;
    if (trace)
    {
        trace->accepted = candidate;
        trace->trainRequested = train;
    }
    if (!train)
    {
        if (advanceHistory)
            motion.observe(candidate, recovery.motionReliable());
        if (trace) trace->motionReliable = advanceHistory && recovery.motionReliable();
        return traceScope.finish(true, advanceHistory ? "accepted_without_learning" : "non_advancing_localized", boundingBox);
    }

    if (trace)
        trace->phase = "classifier_train";

    //sampling new frame based on new location
    //Positive sampling
    samplers[0].staticCast<TrackerSamplerCSC>()->setMode(TrackerSamplerCSC::MODE_INIT_POS);
    sampler->sampling(intImage, boundingBox);
    posSamples = sampler->getSamples();  // copy-assign reuses capacity

    //Negative sampling
    samplers[0].staticCast<TrackerSamplerCSC>()->setMode(TrackerSamplerCSC::MODE_INIT_NEG);
    sampler->sampling(intImage, boundingBox);
    const std::vector<Mat>& currentNegSamples = sampler->getSamples();

    if (posSamples.empty() || currentNegSamples.empty())
    {
        posSamples.clear();
        recovery.suspendLearning();
        return traceScope.finish(false, "no_training_samples", boundingBox);
    }

    //extract features
    featureSet->extraction(posSamples);
    // Mat headers only: posResponse shares the positive response storage, which
    // the response pool will not reuse while this (or any state view) holds it.
    posResponse = featureSet->getResponses();

    featureSet->extraction(currentNegSamples);
    const std::vector<Mat>& negResponse = featureSet->getResponses();  // borrowed, no extraction follows

    //model estimate
    model->setMode(TrackerMILModel::MODE_POSITIVE, posSamples);
    model->modelEstimation(posResponse);
    model->setMode(TrackerMILModel::MODE_NEGATIVE, currentNegSamples);
    model->modelEstimation(negResponse);

    //model update
    model->modelUpdate();
    if (trace)
        trace->classifierTrained = true;
    if (recovery.enabled())
        recovery.learned(candidate, trace);
    motion.observe(candidate, recovery.motionReliable());
    if (trace) trace->motionReliable = recovery.motionReliable();

    posSamples.clear();
    posResponse.clear();
    return traceScope.finish(true, "accepted_and_trained", boundingBox);
}

}}  // namespace tracking::impl

void TrackerMIL::initWithTimestamp(InputArray image, const Rect& boundingBox, double imageTimeSeconds)
{
    CV_Assert(std::isfinite(imageTimeSeconds) && imageTimeSeconds >= 0);
    init(image, boundingBox);
}

bool TrackerMIL::updateWithTimestamp(InputArray image, Rect& boundingBox, double imageTimeSeconds)
{
    CV_Assert(std::isfinite(imageTimeSeconds) && imageTimeSeconds >= 0);
    return update(image, boundingBox);
}

TrackerMIL::Params::Params()
{
    samplerInitInRadius = 3;
    samplerSearchWinSize = 25;
    samplerInitMaxNegNum = 65;
    samplerTrackInRadius = 4;
    samplerTrackMaxPosNum = 100000;
    samplerTrackMaxNegNum = 65;
    featureSetNumFeatures = 250;
}

TrackerMIL::TrackerMIL() = default;


TrackerMIL::~TrackerMIL() = default;

Ptr<TrackerMIL> TrackerMIL::create(const Params& parameters)
{
    return makePtr<impl::TrackerMILImpl>(parameters);
}

}  // namespace cv
