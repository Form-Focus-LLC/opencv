// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "../../precomp.hpp"
#include "tracker_mil_model.hpp"

#include <atomic>

/**
 * TrackerMILModel
 */

namespace cv {
inline namespace tracking {
namespace impl {

TrackerMILModel::TrackerMILModel(const Rect& boundingBox)
{
    currentSample.clear();
    mode = MODE_POSITIVE;
    width = boundingBox.width;
    height = boundingBox.height;
    largestBatch = 0;

    auto initState = Ptr<TrackerStateEstimatorMILBoosting::TrackerMILTargetState>(
            new TrackerStateEstimatorMILBoosting::TrackerMILTargetState(
                Point2f(static_cast<float>(boundingBox.x), static_cast<float>(boundingBox.y)),
                boundingBox.width,
                boundingBox.height,
                true,
                Mat()
            )
        );
    trajectory.emplace_back(initState);
}

void TrackerMILModel::acquireStates(const size_t count)
{
    acquired.clear();
    largestBatch = std::max(largestBatch, count);
    for (size_t i = 0; i < statePool.size(); i++)
    {
        if (statePool[i].use_count() != 1)
            continue;  // still referenced by a map, the trajectory or a caller
        // Observe the final outside owner's release before touching the state,
        // including dropping an idle state's feature view below.
        std::atomic_thread_fence(std::memory_order_acquire);
        if (acquired.size() < count)
            acquired.push_back(i);
        else
            statePool[i]->setFeatures(Mat());  // idle: release its response view
    }
    // Bounded by the live workload (a few detection batches plus the
    // history), not by the number of processed frames.
    const size_t maxPooled = 4 * largestBatch + 4096;
    while (acquired.size() < count && statePool.size() < maxPooled)
    {
        acquired.push_back(statePool.size());
        statePool.push_back(makePtr<MILTargetState>(Point2f(), 0, 0, false, Mat()));
    }
}

void TrackerMILModel::responseToConfidenceMap(const std::vector<Mat>& responses, ConfidenceMap& confidenceMap)
{
    if (currentSample.empty())
    {
        CV_Error(-1, "The samples in Model estimation are empty");
    }

    size_t count = 0;
    for (const auto & response : responses)
        count += static_cast<size_t>(std::max(response.cols, 0));
    acquireStates(count);
    const size_t required = confidenceMap.size() + count;
    if (confidenceMap.capacity() < required)
        confidenceMap.reserve(std::max(required, 2 * confidenceMap.capacity()));
    size_t next = 0;

    for (const auto & response : responses)
    {
        //for each column (one sample) there are #num_feature
        //get informations from currentSample
        for (int j = 0; j < response.cols; j++)
        {

            Size currentSize;
            Point currentOfs;
            currentSample.at(j).locateROI(currentSize, currentOfs);
            bool foreground = false;
            if (mode == MODE_POSITIVE || mode == MODE_ESTIMATON)
            {
                foreground = true;
            }
            else if (mode == MODE_NEGATIVE)
            {
                foreground = false;
            }

            //get the column of the HAAR responses
            Mat singleResponse = response.col(j);

            //create the state (a pooled object nobody else references, or a new one)
            Ptr<TrackerTargetState> currentState;
            if (next < acquired.size())
            {
                const Ptr<MILTargetState>& state = statePool[acquired[next]];
                state->setTargetPosition(currentOfs);
                state->setTargetWidth(width);
                state->setTargetHeight(height);
                state->setTargetFg(foreground);
                state->setFeatures(singleResponse);
                currentState = state;
            }
            else
            {
                currentState = makePtr<MILTargetState>(
                        currentOfs,
                        width,
                        height,
                        foreground, singleResponse
                    );
            }
            next++;

            confidenceMap.emplace_back(currentState, 0.0f);
        }
    }
    acquired.clear();
}

void TrackerMILModel::modelEstimationImpl(const std::vector<Mat>& responses)
{
    if (currentConfidenceMap.capacity() == 0 && !spareMaps.empty())
    {
        currentConfidenceMap.swap(spareMaps.back());
        spareMaps.pop_back();
    }
    responseToConfidenceMap(responses, currentConfidenceMap);
}

void TrackerMILModel::modelUpdateImpl()
{
    // Same condition and count as the eviction TrackerModel::modelUpdate()
    // performs right after this call. The evicted maps release their states
    // now (instead of a few statements later) and their buffers are kept;
    // the base class then erases the emptied entries as before.
    if (maxCMLength != -1 && static_cast<int>(confidenceMaps.size()) >= maxCMLength - 1)
    {
        const int l = std::min(maxCMLength / 2, static_cast<int>(confidenceMaps.size()));
        for (int i = 0; i < l; i++)
        {
            constexpr size_t maxSpare = 8;
            ConfidenceMap evicted;
            evicted.swap(confidenceMaps[i]);
            evicted.clear();
            if (spareMaps.size() < maxSpare)
            {
                spareMaps.emplace_back();
                spareMaps.back().swap(evicted);
            }
        }
    }
}

void TrackerMILModel::commitVerifiedState(const Ptr<TrackerTargetState>& state)
{
    const size_t limit = maxCMLength > 1 ? static_cast<size_t>(maxCMLength) : 10;
    if (trajectory.size() >= limit)
        trajectory.erase(trajectory.begin(), trajectory.begin() + trajectory.size() / 2);
    setLastTargetState(state);
}

void TrackerMILModel::setMode(int trainingMode, const std::vector<Mat>& samples)
{
    currentSample.clear();
    currentSample = samples;

    mode = trainingMode;
}

}}}  // namespace cv::tracking::impl
