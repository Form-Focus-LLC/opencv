// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

// This file is modified from the https://github.com/HonglinChu/NanoTrack/blob/master/ncnn_macos_nanotrack/nanotrack.cpp
// Author, HongLinChu, 1628464345@qq.com
// Adapt to OpenCV, ZihaoMu: zihaomu@outlook.com

// Link to original inference code: https://github.com/HonglinChu/NanoTrack
// Link to original training repo: https://github.com/HonglinChu/SiamTrackers/tree/master/NanoTrack

#include "../precomp.hpp"
#include "detail/tracker_box_smoothing.hpp"
#ifdef HAVE_OPENCV_DNN
#include "opencv2/dnn.hpp"
#endif

namespace cv {

TrackerNano::TrackerNano() = default;
TrackerNano::~TrackerNano()= default;


TrackerNano::Params::Params()
{
    backbone = "backbone.onnx";
    neckhead = "neckhead.onnx";
#ifdef HAVE_OPENCV_DNN
    backend = dnn::DNN_BACKEND_DEFAULT;
    target = dnn::DNN_TARGET_CPU;
#else
    backend = -1;  // invalid value
    target = -1;  // invalid value
#endif
}

#ifdef HAVE_OPENCV_DNN
static void softmax(const Mat& src, Mat& dst, Mat& maxBuffer, Mat& sumBuffer)
{
    CV_Assert(src.dims == 2 && src.rows == 2 && src.type() == CV_32FC1);
    cv::max(src.row(1), src.row(0), maxBuffer);
    dst.create(src.rows, src.cols, src.type());
    subtract(src.row(0), maxBuffer, dst.row(0));
    subtract(src.row(1), maxBuffer, dst.row(1));
    exp(dst, dst);
    add(dst.row(0), dst.row(1), sumBuffer);
    divide(dst.row(0), sumBuffer, dst.row(0));
    divide(dst.row(1), sumBuffer, dst.row(1));
}

static float sizeCal(float w, float h)
{
    const float pad = (w + h) * 0.5f;
    const float sz2 = (w + pad) * (h + pad);
    return sqrt(sz2);
}

static void sizeCal(const Mat& w, const Mat& h, Mat& result,
                    Mat& padBuffer, Mat& widthBuffer, Mat& heightBuffer)
{
    add(w, h, padBuffer);
    multiply(padBuffer, .5, padBuffer);
    add(w, padBuffer, widthBuffer);
    add(h, padBuffer, heightBuffer);
    multiply(widthBuffer, heightBuffer, result);
    cv::sqrt(result, result);
}

// Similar python code: r = np.maximum(r, 1. / r) # r is matrix
static void elementReciprocalMax(Mat& srcDst)
{
    const size_t totalV = srcDst.total();
    auto* ptr = srcDst.ptr<float>(0);
    for (size_t i = 0; i < totalV; i++)
    {
        float val = *(ptr + i);
        *(ptr + i) = std::max(val, 1.0f/val);
    }
}

namespace {
    class TrackerNanoImpl : public TrackerNano
    {
    public:
        explicit TrackerNanoImpl(const TrackerNano::Params& parameters)
        {
            backbone = dnn::readNet(parameters.backbone);
            neckhead = dnn::readNet(parameters.neckhead);

            CV_Assert(!backbone.empty());
            CV_Assert(!neckhead.empty());

            backbone.setPreferableBackend(parameters.backend);
            backbone.setPreferableTarget(parameters.target);
            neckhead.setPreferableBackend(parameters.backend);
            neckhead.setPreferableTarget(parameters.target);
        }

        TrackerNanoImpl(const dnn::Net& _backbone, const dnn::Net& _neckhead) {
            CV_Assert(!_backbone.empty());
            CV_Assert(!_neckhead.empty());

            backbone = _backbone;
            neckhead = _neckhead;
        }

        void init(InputArray image_, const Rect& boundingBox_) CV_OVERRIDE;
        bool update(InputArray image_, Rect& boundingBoxRes) CV_OVERRIDE;
        bool updateWithState(InputArray image_, InputOutputArray temporalState,
                             Rect& boundingBox, double imageTimeSeconds) CV_OVERRIDE;
        float getTrackingScore() CV_OVERRIDE;

        // Save the target bounding box for each frame.
        Size2f targetSize;
        Point2f targetPosition;
        float tracking_score{};

        struct trackerConfig
        {
            float windowInfluence = 0.455f;
            float lr = 0.37f;
            float contextAmount = 0.5;
            bool swapRB = true;
            int totalStride = 16;
            float penaltyK = 0.055f;
        };

    protected:
        const int exemplarSize = 127;
        const int instanceSize = 255;

        trackerConfig trackState;
        int scoreSize{};
        Size imgSize = {0, 0};
        Mat hanningWindow;
        Mat grid2searchX, grid2searchY;

        dnn::Net backbone, neckhead;
        Mat paddingBuffer, cropBuffer;
        Mat templateBlob, searchBlob, templateFeature, searchFeature;
        Mat softmaxBuffer, softmaxMaxBuffer, softmaxSumBuffer;
        Mat predX1, predY1, predX2, predY2, predWidth, predHeight;
        Mat sizePadBuffer, sizeWidthBuffer, sizeHeightBuffer;
        Mat scalePenalty, ratioPrediction, ratioPenalty, penalty, penalizedScore;
        const std::vector<String> outputNames{"output1", "output2"};
        std::vector<Mat> outputs = std::vector<Mat>(2);
        Size seedSize;
        bool initialized = false;

        void getSubwindow(Mat& dstCrop, const Mat& srcImg, Point2f center,
                          int originalSz, int resizeSz);
        bool updateFrame(InputArray image, Rect& boundingBox, Point2f& center, Size2f& size);
        void generateGrids();
    };
}

void TrackerNanoImpl::generateGrids()
{
    const int sz = scoreSize;
    const int sz2 = sz / 2;

    std::vector<float> x1Vec(sz, 0);

    for (int i = 0; i < sz; i++)
    {
        x1Vec[i] = static_cast<float>(i - sz2);
    }

    const Mat x1M(1, sz, CV_32FC1, x1Vec.data());

    cv::repeat(x1M, sz, 1, grid2searchX);
    cv::repeat(x1M.t(), 1, sz, grid2searchY);

    grid2searchX *= trackState.totalStride;
    grid2searchY *= trackState.totalStride;

    grid2searchX += instanceSize/2;
    grid2searchY += instanceSize/2;
}

void TrackerNanoImpl::init(InputArray image_, const Rect &boundingBox_)
{
    initialized = false;
    tracking_score = 0.f;
    scoreSize = (instanceSize - exemplarSize) / trackState.totalStride + 8;
    trackState = trackerConfig();
    const Mat image = image_.getMat();
    CV_Assert(!image.empty() && image.dims == 2 && image.type() == CV_8UC3);
    CV_Assert(boundingBox_.x >= 0 && boundingBox_.y >= 0 &&
              boundingBox_.width > 0 && boundingBox_.height > 0 &&
              static_cast<int64>(boundingBox_.x) + boundingBox_.width <= image.cols &&
              static_cast<int64>(boundingBox_.y) + boundingBox_.height <= image.rows);

    // convert Rect2d from left-up to center.
    targetPosition.x = static_cast<float>(boundingBox_.x) +
        static_cast<float>(boundingBox_.width) * 0.5f;
    targetPosition.y = static_cast<float>(boundingBox_.y) +
        static_cast<float>(boundingBox_.height) * 0.5f;
    targetSize.width = static_cast<float>(boundingBox_.width);
    targetSize.height = static_cast<float>(boundingBox_.height);

    imgSize = image.size();
    seedSize = boundingBox_.size();

    // Extent the bounding box.
    const float sumSz = targetSize.width + targetSize.height;
    const float wExtent = targetSize.width + trackState.contextAmount * sumSz;
    const float hExtent = targetSize.height + trackState.contextAmount * sumSz;
    const int sz = static_cast<int>(cv::sqrt(wExtent * hExtent));

    getSubwindow(cropBuffer, image, targetPosition, sz, exemplarSize);
    dnn::blobFromImage(cropBuffer, templateBlob, 1.0, Size(), Scalar(), trackState.swapRB);
    backbone.setInput(templateBlob);
    backbone.forward(templateFeature);
    neckhead.setInput(templateFeature, "input1");

    createHanningWindow(hanningWindow, Size(scoreSize, scoreSize), CV_32F);
    generateGrids();
    initialized = true;
}

void TrackerNanoImpl::getSubwindow(Mat& dstCrop, const Mat& srcImg, Point2f center,
                                   const int originalSz, const int resizeSz) {
    CV_CheckGT(originalSz, 0, "Nano crop requires a positive extent");
    const Size imgSz = srcImg.size();
    const int c = (originalSz + 1) / 2;

    int context_xmin = static_cast<int>(center.x) - c;
    int context_xmax = context_xmin + originalSz - 1;
    int context_ymin = static_cast<int>(center.y) - c;
    int context_ymax = context_ymin + originalSz - 1;

    const int left_pad = std::max(0, -context_xmin);
    const int top_pad = std::max(0, -context_ymin);
    const int right_pad = std::max(0, context_xmax - imgSz.width + 1);
    const int bottom_pad = std::max(0, context_ymax - imgSz.height + 1);

    context_xmin += left_pad;
    context_xmax += left_pad;
    context_ymin += top_pad;
    context_ymax += top_pad;

    Mat cropImg;
    if (left_pad == 0 && top_pad == 0 && right_pad == 0 && bottom_pad == 0)
    {
        // Crop image without padding.
        cropImg = srcImg(cv::Rect(context_xmin, context_ymin,
                                  context_xmax - context_xmin + 1, context_ymax - context_ymin + 1));
    }
    else // Crop image with padding, and the padding value is avgChans
    {
        const Scalar avgChans = mean(srcImg);
        cv::copyMakeBorder(srcImg, paddingBuffer, top_pad, bottom_pad, left_pad, right_pad,
                           cv::BORDER_CONSTANT, avgChans);
        cropImg = paddingBuffer(cv::Rect(context_xmin, context_ymin,
                                         context_xmax - context_xmin + 1,
                                         context_ymax - context_ymin + 1));
    }
    resize(cropImg, dstCrop, Size(resizeSz, resizeSz));
}

bool TrackerNanoImpl::update(InputArray image_, Rect &boundingBoxRes)
{
    const bool found = updateFrame(image_, boundingBoxRes, targetPosition, targetSize);
    if (found)
    {
        boundingBoxRes = detail::constrainTrackerBox(
            boundingBoxRes, seedSize.width, seedSize.height, imgSize, true);
        targetPosition.x = boundingBoxRes.x + boundingBoxRes.width * .5f;
        targetPosition.y = boundingBoxRes.y + boundingBoxRes.height * .5f;
        targetSize.width = static_cast<float>(boundingBoxRes.width);
        targetSize.height = static_cast<float>(boundingBoxRes.height);
    }
    return found;
}

bool TrackerNanoImpl::updateWithState(InputArray image_, InputOutputArray temporalState,
                                      Rect& boundingBox, double imageTimeSeconds)
{
    CV_Assert(initialized);
    CV_Assert(std::isfinite(imageTimeSeconds) && imageTimeSeconds >= 0.);
    const Mat image = image_.getMat();
    CV_Assert(!image.empty() && image.dims == 2 && image.type() == CV_8UC3);
    Mat stateMat = temporalState.getMat();
    CV_Assert(stateMat.type() == CV_64FC1 && stateMat.rows == 1 && stateMat.cols == 23);
    double* state = stateMat.ptr<double>();
    CV_Assert(state[0] == 3.);
    for (int i = 1; i < 23; ++i)
        CV_Assert(std::isfinite(state[i]));
    CV_Assert(state[1] >= 0. && state[1] <= image.cols);
    CV_Assert(state[2] >= 0. && state[2] <= image.rows);
    CV_Assert(state[3] > 0. && state[3] <= image.cols);
    CV_Assert(state[4] > 0. && state[4] <= image.rows);
    CV_Assert(state[21] > 0. && state[21] <= image.cols && state[21] == std::floor(state[21]));
    CV_Assert(state[22] > 0. && state[22] <= image.rows && state[22] == std::floor(state[22]));
    if (imageTimeSeconds <= state[5])
        return false;

    Point2f center(static_cast<float>(state[1]), static_cast<float>(state[2]));
    Size2f size(static_cast<float>(state[3]), static_cast<float>(state[4]));
    // Mark consumption before inference; Android invalidates every slot after an exception.
    state[5] = imageTimeSeconds;
    detail::TrackerBoxSmoothing smoothing(state + 6);
    const bool found = updateFrame(image, boundingBox, center, size);
    if (found)
    {
        const int seedWidth = static_cast<int>(state[21]);
        const int seedHeight = static_cast<int>(state[22]);
        const Rect rawBox = detail::constrainTrackerBox(
            boundingBox, seedWidth, seedHeight, image.size(), true);
        state[1] = rawBox.x + rawBox.width * .5;
        state[2] = rawBox.y + rawBox.height * .5;
        state[3] = rawBox.width;
        state[4] = rawBox.height;
        boundingBox = smoothing.apply(rawBox, imageTimeSeconds, image.size());
        // Filtering may alter aspect by a pixel. Reapply shape and the hard ceiling,
        // without applying the logarithmic response to the same update twice.
        boundingBox = detail::constrainTrackerBox(
            boundingBox, seedWidth, seedHeight, image.size(), false);
    }
    else
        smoothing.missed();
    return found;
}

bool TrackerNanoImpl::updateFrame(InputArray image_, Rect& boundingBoxRes,
                                  Point2f& center, Size2f& size)
{
    CV_Assert(initialized);
    const Mat image = image_.getMat();
    CV_Assert(!image.empty() && image.dims == 2 && image.type() == CV_8UC3);
    CV_Assert(size.width > 0.f && size.height > 0.f);
    imgSize = image.size();
    const float targetSizeSum = size.width + size.height;
    const float wc = size.width + trackState.contextAmount * targetSizeSum;
    const float hc = size.height + trackState.contextAmount * targetSizeSum;
    const float sz = cv::sqrt(wc * hc);
    CV_Assert(std::isfinite(sz) && sz > 0.f);
    const float scaleZ = exemplarSize / sz;
    const float searchExtent = sz * (static_cast<float>(instanceSize) / exemplarSize);

    getSubwindow(cropBuffer, image, center, std::max(1, cvRound(searchExtent)), instanceSize);
    dnn::blobFromImage(cropBuffer, searchBlob, 1.0, Size(), Scalar(), trackState.swapRB);
    backbone.setInput(searchBlob);
    backbone.forward(searchFeature);
    neckhead.setInput(searchFeature, "input2");
    neckhead.forward(outputs, outputNames);
    CV_Assert(outputs.size() == 2);

    const Mat clsScore = outputs[0].reshape(1, 2);
    const Mat bboxPred = outputs[1].reshape(1, 4);
    CV_Assert(clsScore.cols == scoreSize * scoreSize &&
              bboxPred.cols == scoreSize * scoreSize);
    softmax(clsScore, softmaxBuffer, softmaxMaxBuffer, softmaxSumBuffer);
    const Mat score = softmaxBuffer.row(1).reshape(1, scoreSize);
    const Mat bbox0 = bboxPred.row(0).reshape(1, scoreSize);
    const Mat bbox1 = bboxPred.row(1).reshape(1, scoreSize);
    const Mat bbox2 = bboxPred.row(2).reshape(1, scoreSize);
    const Mat bbox3 = bboxPred.row(3).reshape(1, scoreSize);
    subtract(grid2searchX, bbox0, predX1);
    subtract(grid2searchY, bbox1, predY1);
    add(grid2searchX, bbox2, predX2);
    add(grid2searchY, bbox3, predY2);
    subtract(predX2, predX1, predWidth);
    subtract(predY2, predY1, predHeight);

    // Compare predicted shape with target dimensions, not target screen position.
    sizeCal(predWidth, predHeight, scalePenalty,
            sizePadBuffer, sizeWidthBuffer, sizeHeightBuffer);
    divide(scalePenalty, sizeCal(size.width * scaleZ, size.height * scaleZ), scalePenalty);
    elementReciprocalMax(scalePenalty);
    divide(predWidth, predHeight, ratioPrediction);
    divide(size.width / size.height, ratioPrediction, ratioPenalty);
    elementReciprocalMax(ratioPenalty);

    multiply(ratioPenalty, scalePenalty, penalty);
    subtract(penalty, Scalar::all(1), penalty);
    multiply(penalty, -trackState.penaltyK, penalty);
    exp(penalty, penalty);
    multiply(penalty, score, penalizedScore);
    addWeighted(penalizedScore, 1. - trackState.windowInfluence,
                hanningWindow, trackState.windowInfluence, 0., penalizedScore);

    int bestID[2] = {0, 0};
    minMaxIdx(penalizedScore, nullptr, nullptr, nullptr, bestID);
    tracking_score = penalizedScore.at<float>(bestID);

    const float x1 = predX1.at<float>(bestID);
    const float x2 = predX2.at<float>(bestID);
    const float y1 = predY1.at<float>(bestID);
    const float y2 = predY2.at<float>(bestID);
    const float predictedCenterX = (x1 + x2) * .5f;
    const float predictedCenterY = (y1 + y2) * .5f;
    const float predictedWidth = (x2 - x1) / scaleZ;
    const float predictedHeight = (y2 - y1) / scaleZ;
    const float deltaX = (predictedCenterX - instanceSize * .5f) / scaleZ;
    const float deltaY = (predictedCenterY - instanceSize * .5f) / scaleZ;
    const float learningRate = penalty.at<float>(bestID) *
        score.at<float>(bestID) * trackState.lr;

    const float resultX = std::max(0.f, std::min(static_cast<float>(imgSize.width), center.x + deltaX));
    const float resultY = std::max(0.f, std::min(static_cast<float>(imgSize.height), center.y + deltaY));
    const float resultWidth = std::max(10.f, std::min(static_cast<float>(imgSize.width),
        predictedWidth * learningRate + (1.f - learningRate) * size.width));
    const float resultHeight = std::max(10.f, std::min(static_cast<float>(imgSize.height),
        predictedHeight * learningRate + (1.f - learningRate) * size.height));
    center = Point2f(resultX, resultY);
    size = Size2f(resultWidth, resultHeight);
    boundingBoxRes = Rect(static_cast<int>(resultX - resultWidth * .5f),
                          static_cast<int>(resultY - resultHeight * .5f),
                          static_cast<int>(resultWidth), static_cast<int>(resultHeight));
    return true;
}

float TrackerNanoImpl::getTrackingScore()
{
    return tracking_score;
}

Ptr<TrackerNano> TrackerNano::create(const TrackerNano::Params& parameters)
{
    return makePtr<TrackerNanoImpl>(parameters);
}

Ptr<TrackerNano> TrackerNano::create(const dnn::Net& backbone, const dnn::Net& neckhead)
{
    return makePtr<TrackerNanoImpl>(backbone, neckhead);
}

#else  // OPENCV_HAVE_DNN
Ptr<TrackerNano> TrackerNano::create(const TrackerNano::Params& parameters)
{
    CV_UNUSED(parameters);
    CV_Error(cv::Error::StsNotImplemented, "to use NanoTrack, the tracking module needs to be built with opencv_dnn !");
}
#endif  // OPENCV_HAVE_DNN
}
