// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "../precomp.hpp"
#include "detail/tracker_mil_model.hpp"

#include "detail/tracker_feature_haar.impl.hpp"

namespace cv {
inline namespace tracking {
namespace impl {

using detail::tracking::internal::TrackerFeatureHAAR;


class TrackerMILImpl CV_FINAL : public TrackerMIL
{
public:
    TrackerMILImpl(const Params& parameters);

    void init(InputArray image, const Rect& boundingBox) CV_OVERRIDE;
    bool update(InputArray image, Rect& boundingBox) CV_OVERRIDE;

    void compute_integral(const Mat& img, Mat& ii_img);

    Params params;

    Ptr<TrackerMILModel> model;
    Ptr<TrackerSampler> sampler;
    Ptr<TrackerFeatureSet> featureSet;

private:
    Mat acquireIntegral(int rows, int cols);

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
    const Mat input = image.getMat();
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
    // Failure after initialization starts invalidates the tracker. The Java
    // boundary propagates cv::Exception to the manager's drained rebuild path.
    model.release();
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

        posSamples.clear();
        negSamples.clear();
        posResponse.clear();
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

bool TrackerMILImpl::update(InputArray image, Rect& boundingBox)
{
    CV_Assert(model && sampler && featureSet);
    const Mat input = image.getMat();
    CV_Assert(!input.empty() && input.dims == 2 && (input.depth() == CV_8U || input.depth() == CV_32F));
    Mat intImage;
    compute_integral(image.getMat(), intImage);

    //get the last location [AAM] X(k-1)
    const Ptr<TrackerTargetState> lastLocation = model->getLastTargetState();
    const Rect lastBoundingBox(
        static_cast<int>(lastLocation->getTargetPosition().x),
        static_cast<int>(lastLocation->getTargetPosition().y),
        lastLocation->getTargetWidth(),
        lastLocation->getTargetHeight());

    //sampling new frame based on last location
    auto& samplers = sampler->getSamplers();
    CV_Assert(!samplers.empty());
    CV_Assert(samplers[0]);
    samplers[0].staticCast<TrackerSamplerCSC>()->setMode(TrackerSamplerCSC::MODE_DETECT);
    sampler->sampling(intImage, lastBoundingBox);
    // Borrowed: valid until the next sampler->sampling() call below, and only
    // used before it (the model takes its own copy in setMode()).
    const std::vector<Mat>& detectSamples = sampler->getSamples();
    if (detectSamples.empty())
        return false;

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

    if (!model->runStateEstimator())
    {
        return false;
    }

    const Ptr<TrackerTargetState> currentState = model->getLastTargetState();
    boundingBox = Rect(
        static_cast<int>(currentState->getTargetPosition().x),
        static_cast<int>(currentState->getTargetPosition().y),
        currentState->getTargetWidth(),
        currentState->getTargetHeight());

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
        return false;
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

    posSamples.clear();
    posResponse.clear();
    return true;
}

}}  // namespace tracking::impl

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
