// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "../../precomp.hpp"
#include "opencv2/video/detail/tracking.detail.hpp"
#include "tracking_feature.hpp"

#include <climits>

namespace cv {
namespace detail {
inline namespace tracking {
inline namespace internal {

class TrackerFeatureHAAR : public TrackerFeature
{
public:
    struct Params
    {
        Params();
        int numFeatures;  //!< # of rects
        Size rectSize;  //!< rect size
        bool isIntegral;  //!< true if input images are integral, false otherwise
    };

    TrackerFeatureHAAR(const TrackerFeatureHAAR::Params& parameters = TrackerFeatureHAAR::Params());

    virtual ~TrackerFeatureHAAR() CV_OVERRIDE {}

protected:
    bool computeImpl(const std::vector<Mat>& images, Mat& response) CV_OVERRIDE;

private:
    Mat acquireResponse(int numFeatures, int numSamples);

    Params params;
    Ptr<CvHaarEvaluator> featureEvaluator;

    /* Response storage owned by this extractor (one per tracker instance).
     * A response handed out by computeImpl() is a reference-counted view of
     * one of these blocks; feature-Mat views held by target states, model
     * history, the trajectory or the caller keep it alive and also mark it as
     * busy. A block is only rewritten once this pool is its sole owner
     * (refcount == 1), so retained responses are never overwritten. Blocks
     * still referenced elsewhere when the extractor is destroyed simply stay
     * alive with their remaining owners. */
    struct ResponseBlock
    {
        Mat data;
        uint64 lastUse;
        ResponseBlock(const Mat& value, uint64 tick) : data(value), lastUse(tick) {}
    };
    std::vector<ResponseBlock> responsePool;
    uint64 responseTick;
};

/**
 * Parameters
 */

TrackerFeatureHAAR::Params::Params()
{
    numFeatures = 250;
    rectSize = Size(100, 100);
    isIntegral = false;
}

TrackerFeatureHAAR::TrackerFeatureHAAR(const TrackerFeatureHAAR::Params& parameters)
    : params(parameters)
    , responseTick(0)
{
    CvHaarFeatureParams haarParams;
    haarParams.numFeatures = params.numFeatures;
    haarParams.isIntegral = params.isIntegral;
    featureEvaluator = makePtr<CvHaarEvaluator>();
    featureEvaluator->init(&haarParams, 1, params.rectSize);
}

class Parallel_compute : public cv::ParallelLoopBody
{
private:
    // Borrowed for the duration of the parallel_for_ call only. The sample
    // list and the output header were previously copied into the body (one
    // vector allocation plus a refcount round-trip per sample per call).
    const CvHaarEvaluator& featureEvaluator;
    const std::vector<Mat>& images;
    Mat& response;

public:
    Parallel_compute(const CvHaarEvaluator& fe, const std::vector<Mat>& img, Mat& resp)
        : featureEvaluator(fe)
        , images(img)
        , response(resp)
    {
    }

    virtual void operator()(const cv::Range& r) const CV_OVERRIDE
    {
        const std::vector<CvHaarEvaluator::FeatureHaar>& features = featureEvaluator.getFeatures();
        const int numFeatures = featureEvaluator.getNumFeatures();
        for (int jf = r.start; jf != r.end; ++jf)
        {
            int cols = images[jf].cols;
            int rows = images[jf].rows;
            for (int j = 0; j < numFeatures; j++)
            {
                float res = 0;
                features[j].eval(images[jf], Rect(0, 0, cols, rows), &res);
                // Each body writes only its own sample columns (as before), but
                // through the row pointer instead of a temporary Mat_ header.
                response.ptr<float>(j)[jf] = res;
            }
        }
    }
};

/* Returns a continuous numFeatures x numSamples CV_32FC1 matrix whose storage
 * is shared with (and kept alive by) a pooled block. Values are not
 * initialized; computeImpl() writes every element. */
Mat TrackerFeatureHAAR::acquireResponse(int numFeatures, int numSamples)
{
    CV_Assert(numFeatures > 0 && numSamples >= 0);
    const size_t needed = (size_t)numFeatures * (size_t)numSamples;
    if (needed == 0)
        return Mat(numFeatures, numSamples, CV_32FC1);  // no storage involved

    // Capacity granularity: 16 samples.
    const size_t granule = (size_t)numFeatures * 16;
    const size_t maxPooled = 48;  // bounded even if callers retain many responses
    // A free block not handed out for this many acquisitions (~32 MIL updates,
    // i.e. several history/trajectory eviction cycles) is returned to the
    // system, so the pool shrinks again when the workload does.
    const uint64 maxIdleTicks = 96;
    const uint64 tick = ++responseTick;

    // Free (exclusively pool-owned) blocks: the best fit, a same-class block
    // that can be grown, and any idle block.
    int best = -1, grow = -1, idle = -1;
    for (size_t i = 0; i < responsePool.size(); i++)
    {
        const Mat& block = responsePool[i].data;
        // Atomic (acq_rel) read: if we are the sole owner, every write made
        // through views released by other owners happens-before our reuse.
        if (!block.u || CV_XADD(&block.u->refcount, 0) != 1)
            continue;  // still referenced by a state, the history or a caller
        if (tick - responsePool[i].lastUse > maxIdleTicks)
        {
            // Stale: drop it (swap-remove, then re-examine slot i).
            responsePool[i] = responsePool.back();
            responsePool.pop_back();
            i--;
            continue;
        }
        const size_t capacity = block.total();
        if (capacity >= needed)
        {
            // Never hand a much larger block to a small response: the history
            // keeps small responses alive for several frames and must not pin
            // detection-sized blocks.
            if (capacity <= 2 * (needed + granule) && (best < 0 || capacity < responsePool[best].data.total()))
                best = (int)i;
        }
        else if (4 * capacity >= needed && (grow < 0 || capacity > responsePool[grow].data.total()))
            grow = (int)i;
        if (idle < 0)
            idle = (int)i;
    }

    Mat block;
    if (best >= 0)
    {
        block = responsePool[best].data;
        responsePool[best].lastUse = tick;
    }
    else
    {
        // New/grown capacity: rounded up to the granule, with 1/8 headroom when
        // an existing block has to grow (sample counts tend to creep up).
        const size_t target = grow >= 0 ? needed + needed / 8 : needed;
        const size_t capacity = ((target + granule - 1) / granule) * granule;
        CV_Assert(capacity <= (size_t)INT_MAX);
        int slot = grow;
        if (slot < 0 && responsePool.size() >= maxPooled)
            slot = idle;  // pool full: re-size any idle block
        if (slot >= 0)
        {
            // This pool is the block's only owner, so dropping the old storage
            // cannot invalidate anything still in use.
            responsePool[slot].data.release();
            responsePool[slot].data.create(1, (int)capacity, CV_32FC1);
            block = responsePool[slot].data;
            responsePool[slot].lastUse = tick;
        }
        else
        {
            // Every pooled block of this size class is live: the pool grows to
            // the peak number of simultaneously retained responses, which the
            // history and trajectory limits bound.
            block.create(1, (int)capacity, CV_32FC1);
            if (responsePool.size() < maxPooled)
            {
                responsePool.push_back(ResponseBlock(block, tick));
            }
        }
    }
    return block.colRange(0, (int)needed).reshape(1, numFeatures);
}

bool TrackerFeatureHAAR::computeImpl(const std::vector<Mat>& images, Mat& response)
{
    if (images.empty())
    {
        return false;
    }

    int numFeatures = featureEvaluator->getNumFeatures();

    response = acquireResponse(numFeatures, (int)images.size());

    //for each sample compute #n_feature -> put each feature (n Rect) in response
    parallel_for_(Range(0, (int)images.size()), Parallel_compute(*featureEvaluator, images, response));

    return true;
}

}}}}  // namespace cv::detail::tracking::internal
