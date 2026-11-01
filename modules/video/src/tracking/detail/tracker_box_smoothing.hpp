// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory.
#ifndef OPENCV_TRACKER_BOX_SMOOTHING_HPP
#define OPENCV_TRACKER_BOX_SMOOTHING_HPP
#include <opencv2/core.hpp>
#include <algorithm>
#include <cmath>
namespace cv { namespace detail {
// Output-only One Euro smoothing, matching the app's MediaPipeBoundingBoxSmoothing
// defaults in working-image pixels. One serialized tracker owns all history.
// Never feed these coordinates into tracker search, classification or motion state.
class TrackerBoxSmoothing
{
public:
    static constexpr int STATE_SIZE = 15;
    explicit TrackerBoxSmoothing(float cutoff = 0.075f, float speed = 50.f)
        : minCutoff(cutoff), beta(speed), state(ownedState) { reset(); }
    // Borrow caller-owned CV_64F storage for this synchronous call. No copying or ownership.
    explicit TrackerBoxSmoothing(double* externalState)
        : minCutoff(0.075f), beta(50.f), state(externalState) {}
    TrackerBoxSmoothing(const TrackerBoxSmoothing&) = delete;
    TrackerBoxSmoothing& operator=(const TrackerBoxSmoothing&) = delete;

    void reset()
    {
        state[14] = false;
        state[12] = -1.;
        state[13] = 0;
    }

    void missed()
    {
        // Retain history across one/two misses; never filter a fabricated sample.
        if (++state[13] >= 3) reset();
    }

    Rect apply(const Rect& box, double time, Size frameSize)
    {
        // Raw unsafe geometry must reach Android's safety gate without being hidden
        // by lagging output. Duplicate/backward times never mutate filter history.
        if (box.x <= 0 || box.y <= 0 || box.width <= 0 || box.height <= 0 ||
            static_cast<int64>(box.x) + box.width >= frameSize.width ||
            static_cast<int64>(box.y) + box.height >= frameSize.height)
        {
            reset();
            return box;
        }
        if (state[14] && time <= state[12]) return box;
        if (state[14] && time - state[12] > 0.5) reset();
        const float values[4] = {static_cast<float>(box.x), static_cast<float>(box.y),
                                static_cast<float>(box.x + box.width),
                                static_cast<float>(box.y + box.height)};
        if (!state[14])
        {
            for (int i = 0; i < 4; ++i)
            {
                state[i] = state[4+i] = values[i];
                state[8+i] = 0.f;
            }
            state[14] = true;
            state[12] = time;
            state[13] = 0;
            return box;
        }
        const float frequency = static_cast<float>(1. / (time - state[12]));
        const float derivativeAlpha = alpha(1.f, frequency);
        const float valueScale = 2.f / (box.width + static_cast<float>(box.height));
        for (int i = 0; i < 4; ++i)
        {
            const float velocity = (values[i] - state[i]) * valueScale * frequency;
            state[8+i] = lowPass(velocity, state[8+i], derivativeAlpha);
            const float valueAlpha = alpha(minCutoff + beta * std::abs(static_cast<float>(state[8+i])), frequency);
            const float smoothed = lowPass(values[i], state[4+i], valueAlpha);
            // Derivative cancellation at a reversal can temporarily lower cutoff.
            // Limit display lag to three working-image pixels without moving the
            // raw model/search state or bypassing appearance verification.
            state[4+i] = std::max(values[i] - 3.f, std::min(values[i] + 3.f, smoothed));
            state[i] = values[i];
        }
        state[12] = time;
        state[13] = 0;
        const int left = cvRound(std::min(state[4], state[6]));
        const int top = cvRound(std::min(state[5], state[7]));
        const int right = cvRound(std::max(state[4], state[6]));
        const int bottom = cvRound(std::max(state[5], state[7]));
        return Rect(left, top, std::max(1, right - left), std::max(1, bottom - top));
    }

private:
    static float alpha(float cutoff, float frequency)
    {
        return 1.f / (1.f + frequency / (2.f * static_cast<float>(CV_PI) * cutoff));
    }
    static float lowPass(float value, float previous, float alpha)
    {
        return alpha * value + (1.f - alpha) * previous;
    }
    const float minCutoff, beta;
    double ownedState[STATE_SIZE] = {};
    double* const state;
};

}} // namespace cv::detail
#endif
