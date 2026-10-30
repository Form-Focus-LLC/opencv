// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef __OPENCV_TRACKER_MIL_MODEL_HPP__
#define __OPENCV_TRACKER_MIL_MODEL_HPP__

#include "opencv2/video/detail/tracking.detail.hpp"
#include "tracker_mil_state.hpp"

namespace cv {
inline namespace tracking {
namespace impl {

using namespace cv::detail::tracking;

/**
 * \brief Implementation of TrackerModel for MIL algorithm
 */
class TrackerMILModel : public TrackerModel
{
public:
    enum
    {
        MODE_POSITIVE = 1,  // mode for positive features
        MODE_NEGATIVE = 2,  // mode for negative features
        MODE_ESTIMATON = 3  // mode for estimation step
    };

    /**
   * \brief Constructor
   * \param boundingBox The first boundingBox
   */
    explicit TrackerMILModel(const Rect& boundingBox);

    /**
   * \brief Destructor
   */
    ~TrackerMILModel() override = default;

    /**
   * \brief Set the mode
   */
    void setMode(int trainingMode, const std::vector<Mat>& samples);

    // Localization can advance without training; bound trajectory in that case too.
    void commitVerifiedState(const Ptr<TrackerTargetState>& state);

    /**
   * \brief Create the ConfidenceMap from a list of responses
   * \param responses The list of the responses
   * \param confidenceMap The output
   */
    void responseToConfidenceMap(const std::vector<Mat>& responses, ConfidenceMap& confidenceMap);

protected:
    void modelEstimationImpl(const std::vector<Mat>& responses) CV_OVERRIDE;
    void modelUpdateImpl() CV_OVERRIDE;

private:
    typedef TrackerStateEstimatorMILBoosting::TrackerMILTargetState MILTargetState;

    void acquireStates(size_t count);

    int mode;
    std::vector<Mat> currentSample;

    int width;  //initial width of the boundingBox
    int height;  //initial height of the boundingBox

    /* Target-state objects owned by this model. A pooled state is handed out
     * again only when the pool holds its last reference (use_count() == 1),
     * i.e. after every confidence map, history entry, trajectory slot and
     * caller-held Ptr has released it; until then its position, size, label
     * and feature view never change. Idle states drop their feature views so
     * they do not pin response storage. */
    std::vector<Ptr<MILTargetState> > statePool;
    std::vector<size_t> acquired;  // pool indices of exclusive states for the current batch
    size_t largestBatch;

    // Cleared buffers of confidence maps evicted from the history; reused for
    // the next current confidence map instead of allocating a fresh one.
    std::vector<ConfidenceMap> spareMaps;
};

}}}  // namespace cv::tracking::impl

#endif
