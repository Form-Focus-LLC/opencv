// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

// Author, PengyuLiu, 1872918507@qq.com

#include "../precomp.hpp"
#include "detail/tracker_box_smoothing.hpp"
#ifdef HAVE_OPENCV_DNN
#include "opencv2/dnn.hpp"
#endif

namespace cv {

TrackerVit::TrackerVit()
{
    // nothing
}

TrackerVit::~TrackerVit()
{
    // nothing
}

TrackerVit::Params::Params()
{
    net = "vitTracker.onnx";
    meanvalue = Scalar{0.485, 0.456, 0.406}; // normalized mean (already divided by 255)
    stdvalue = Scalar{0.229, 0.224, 0.225};  // normalized std (already divided by 255)
#ifdef HAVE_OPENCV_DNN
    backend = dnn::DNN_BACKEND_DEFAULT;
    target = dnn::DNN_TARGET_CPU;
#else
    backend = -1;  // invalid value
    target = -1;  // invalid value
#endif
    tracking_score_threshold = 0.20f; // safe threshold to filter out black frames
}

#ifdef HAVE_OPENCV_DNN

class TrackerVitImpl : public TrackerVit
{
public:
    TrackerVitImpl(const TrackerVit::Params& parameters)
    {
        net = dnn::readNet(parameters.net);
        CV_Assert(!net.empty());

        net.setPreferableBackend(parameters.backend);
        net.setPreferableTarget(parameters.target);

        i2bp.mean = parameters.meanvalue * 255.0;
        i2bp.scalefactor = (1.0 / parameters.stdvalue) * (1 / 255.0);
        tracking_score_threshold = parameters.tracking_score_threshold;
    }

    TrackerVitImpl(const dnn::Net& model, Scalar meanvalue, Scalar stdvalue, float _tracking_score_threshold)
    {
        CV_Assert(!model.empty());

        net = model;
        i2bp.mean = meanvalue * 255.0;
        i2bp.scalefactor = (1.0 / stdvalue) * (1 / 255.0);
        tracking_score_threshold = _tracking_score_threshold;
    }

    void init(InputArray image, const Rect& boundingBox) CV_OVERRIDE;
    bool update(InputArray image, Rect& boundingBox) CV_OVERRIDE;
    bool updateWithState(InputArray image, InputOutputArray temporalState, Rect& boundingBox, double imageTimeSeconds) CV_OVERRIDE;
    float getTrackingScore() CV_OVERRIDE;

    Rect rect_last;
    float tracking_score = 0.0f;

    float tracking_score_threshold;
    dnn::Image2BlobParams i2bp;


protected:
    void preprocess(const Mat& src, Mat& dst, Size size);

    const Size searchSize{256, 256};
    const Size templateSize{128, 128};

    Mat hanningWindow;

    // One tracker is serialized by its caller. Scratch is never shared across trackers.
    // Keep template and search blobs separate: setInput may retain their storage.
    Mat cropBuffer, colorBuffer, resizedBuffer, templateBlob, searchBlob;
    bool initialized = false;
    bool updateFrame(InputArray image, Rect& boundingBox, Rect& searchRect);

    dnn::Net net;
};

static int crop_image(const Mat& src, Mat& dst, Rect box, int factor,
                      Mat& padding, Mat& color)
{
    CV_CheckGT(box.width, 0, "ViT crop requires a positive target width");
    CV_CheckGT(box.height, 0, "ViT crop requires a positive target height");
    CV_CheckLE(box.width, src.cols, "ViT target width exceeds the working frame");
    CV_CheckLE(box.height, src.rows, "ViT target height exceeds the working frame");
    CV_CheckGE(box.x, -box.width, "ViT target is outside the working frame");
    CV_CheckGE(box.y, -box.height, "ViT target is outside the working frame");
    CV_CheckLT(box.x, src.cols, "ViT target is outside the working frame");
    CV_CheckLT(box.y, src.rows, "ViT target is outside the working frame");
    int x = box.x, y = box.y, w = box.width, h = box.height;
    double extent = sqrt(static_cast<double>(w) * h) * factor;
    CV_CheckLE(extent, static_cast<double>(INT_MAX / 4), "ViT crop is too large");
    int crop_sz = cvCeil(extent);

    int x1 = x + (w - crop_sz) / 2;
    int x2 = x1 + crop_sz;
    int y1 = y + (h - crop_sz) / 2;
    int y2 = y1 + crop_sz;

    int x1_pad = std::max(0, -x1);
    int y1_pad = std::max(0, -y1);
    int x2_pad = std::max(x2 - src.size[1] + 1, 0);
    int y2_pad = std::max(y2 - src.size[0] + 1, 0);

    Rect roi(x1 + x1_pad, y1 + y1_pad, x2 - x2_pad - x1 - x1_pad, y2 - y2_pad - y1 - y1_pad);
    CV_CheckGT(roi.width, 0, "ViT crop has no image overlap");
    CV_CheckGT(roi.height, 0, "ViT crop has no image overlap");
    if (src.channels() == 4)
    {
        // The legacy +1 border rule excludes the final column/row from roi,
        // then copyMakeBorder borrows it from the owning image. Include those
        // real pixels before cvtColor detaches the ROI from its parent.
        if (x2_pad > 0) { ++roi.width; --x2_pad; }
        if (y2_pad > 0) { ++roi.height; --y2_pad; }
    }
    // Android's former full-frame cvtColor produced an owning BGR Mat. Strip only
    // the RGBA parent's ROI metadata so padding cannot read outside the supplied
    // frame when it is a strided view. Keep its row stride and borrow the pixels.
    Mat frame = src.channels() == 4 ? Mat(src.rows, src.cols, src.type(), src.data, src.step) : src;
    Mat im_crop = frame(roi);
    if (src.channels() == 4)
    {
        // Convert only real crop pixels, never synthetic padding or the full frame.
        // Resizing BGR preserves the ARM kernel's original rounding behavior.
        cvtColor(im_crop, color, COLOR_RGBA2BGR);
        im_crop = color;
    }
    if (x1_pad == 0 && y1_pad == 0 && x2_pad == 0 && y2_pad == 0)
        dst = im_crop; // Borrowed only through this synchronous init/update call.
    else
    {
        copyMakeBorder(im_crop, padding, y1_pad, y2_pad, x1_pad, x2_pad, BORDER_CONSTANT);
        dst = padding;
    }

    return crop_sz;
}

// Form Focus: CV_8UC4 is Android RGBA, CV_8UC3 retains the upstream BGR contract.
// crop_image converts RGBA before resize; ARM rounds RGBA and BGR differently.
// Fuse byte-to-float conversion, normalization and NCHW packing.
// Preserve the 4.12 coefficients and interpolation; changing model normalization
// is a separate behavior change, not a preprocessing optimization.
static void vit_preprocess(const Mat& src, Mat& dst, Size size,
                           Mat& resized, const dnn::Image2BlobParams& params)
{
    resize(src, resized, size);
    if (src.depth() != CV_8U)
    {
        dnn::blobFromImageWithParams(resized, dst, params);
        return;
    }

    const int shape[] = {1, 3, size.height, size.width};
    dst.create(4, shape, CV_32F);
    for (int c = 0; c < 3; ++c)
    {
        float* output = dst.ptr<float>(0, c);
        const float mean = static_cast<float>(params.mean[c]);
        const float scale = static_cast<float>(params.scalefactor[c]);
        for (int y = 0; y < size.height; ++y)
        {
            const uchar* row = resized.ptr<uchar>(y);
            for (int x = 0; x < size.width; ++x)
                output[y * size.width + x] = (row[x * 3 + c] - mean) * scale;
        }
    }
}

void TrackerVitImpl::preprocess(const Mat& src, Mat& dst, Size size)
{
    vit_preprocess(src, dst, size, resizedBuffer, i2bp);
}

static Mat hann1d(int sz, bool centered = true) {
    Mat hanningWindow(sz, 1, CV_32FC1);
    float* data = hanningWindow.ptr<float>(0);

    if(centered) {
        for(int i = 0; i < sz; i++) {
            float val = 0.5f * (1.f - std::cos(static_cast<float>(2 * M_PI / (sz + 1)) * (i + 1)));
            data[i] = val;
        }
    }
    else {
        int half_sz = sz / 2;
        for(int i = 0; i <= half_sz; i++) {
            float val = 0.5f * (1.f + std::cos(static_cast<float>(2 * M_PI / (sz + 2)) * i));
            data[i] = val;
            data[sz - 1 - i] = val;
        }
    }

    return hanningWindow;
}

static Mat hann2d(Size size, bool centered = true) {
    int rows = size.height;
    int cols = size.width;

    Mat hanningWindowRows = hann1d(rows, centered);
    Mat hanningWindowCols = hann1d(cols, centered);

    Mat hanningWindow = hanningWindowRows * hanningWindowCols.t();

    return hanningWindow;
}

static void updateLastRect(float cx, float cy, float w, float h, int crop_size, Rect &rect_last)
{
    int x0 = rect_last.x + (rect_last.width - crop_size) / 2;
    int y0 = rect_last.y + (rect_last.height - crop_size) / 2;

    float x1 = cx - w / 2, y1 = cy - h / 2;
    rect_last.x = cvFloor(x1 * crop_size + x0);
    rect_last.y = cvFloor(y1 * crop_size + y0);
    rect_last.width = cvFloor(w * crop_size);
    rect_last.height = cvFloor(h * crop_size);
}

void TrackerVitImpl::init(InputArray image_, const Rect &boundingBox_)
{
    initialized = false;
    tracking_score = 0.0f;
    Mat image = image_.getMat();
    CV_Assert(!image.empty() && image.dims == 2);
    CV_Assert(image.type() == CV_8UC3 || image.type() == CV_8UC4 || image.type() == CV_32FC3);
    Mat crop;
    crop_image(image, crop, boundingBox_, 2, cropBuffer, colorBuffer);
    preprocess(crop, templateBlob, templateSize);
    net.setInput(templateBlob, "template");
    Size size(16, 16);
    hanningWindow = hann2d(size, true);
    rect_last = boundingBox_;
    initialized = true;
}

bool TrackerVitImpl::update(InputArray image, Rect& boundingBox)
{
    return updateFrame(image, boundingBox, rect_last);
}

// Fixed seed-relative area prior. Preserve the selected aspect in working pixels;
// Android's inverse display transform restores the aspect the user actually drew.
static double vitLimitedArea(double proposedArea, double seedArea)
{
    const double knee = seedArea * 1.10;
    const double span = seedArea * 0.15;
    if (proposedArea <= knee) return proposedArea;
    // Unit slope at the knee, then logarithmically decreasing response, asymptotic
    // to 1.25 * seedArea. Never compound the limit against a prior frame's area.
    const double growth = std::log1p((proposedArea - knee) / span);
    return knee + span * (growth / (1. + growth));
}

static bool vitSafeBox(const Rect& box, Size frame)
{
    return box.x > 0 && box.y > 0 && box.width > 0 && box.height > 0 &&
        static_cast<int64>(box.x) + box.width < frame.width &&
        static_cast<int64>(box.y) + box.height < frame.height;
}

static Rect vitConstrainBox(const Rect& proposed, int seedWidth, int seedHeight,
                            Size frame, bool softenExpansion)
{
    // Do not turn a raw unsafe result into an apparently valid observation.
    if (!vitSafeBox(proposed, frame)) return proposed;
    const double seedArea = static_cast<double>(seedWidth) * seedHeight;
    const double proposedArea = static_cast<double>(proposed.width) * proposed.height;
    const double area = softenExpansion ? vitLimitedArea(proposedArea, seedArea)
                                       : std::min(proposedArea, seedArea * 1.25);
    const double scale = std::sqrt(area / seedArea);
    // Nearest-pixel dimensions avoid systematic shrinkage from repeated flooring.
    // A box already within rounding tolerance needs no second aspect adjustment.
    const double cap = seedArea * 1.25;
    if (!softenExpansion && proposedArea <= cap &&
        std::abs(proposed.width * static_cast<double>(seedHeight) -
                 proposed.height * static_cast<double>(seedWidth)) <= .5 * (seedWidth + seedHeight))
        return proposed;
    int width = std::max(1, cvRound(seedWidth * scale));
    int height = std::max(1, cvRound(seedHeight * scale));
    if (static_cast<double>(width) * height > cap)
    {
        // Select the feasible one-pixel correction that best retains seed aspect.
        const bool canReduceWidth = width > 1 && static_cast<double>(width - 1) * height <= cap;
        const bool canReduceHeight = height > 1 && static_cast<double>(height - 1) * width <= cap;
        if (canReduceWidth && (!canReduceHeight ||
            std::abs((width - 1.) * seedHeight - height * static_cast<double>(seedWidth)) <=
            std::abs(width * static_cast<double>(seedHeight) - (height - 1.) * seedWidth)))
            --width;
        else if (canReduceHeight) --height;
        else { width = std::max(1, width - 1); height = std::max(1, height - 1); }
    }
    return Rect(cvRound(proposed.x + (proposed.width - width) * .5),
                cvRound(proposed.y + (proposed.height - height) * .5), width, height);
}

bool TrackerVitImpl::updateWithState(InputArray image, InputOutputArray temporalState,
                                    Rect& boundingBox, double imageTimeSeconds)
{
    CV_Assert(initialized);
    CV_Assert(std::isfinite(imageTimeSeconds) && imageTimeSeconds >= 0.);
    // Resource-owned state: schema marker, raw rectangle, admitted image time,
    // then 15 One Euro values and immutable seed width/height. The instance keeps its model.
    Mat stateMat = temporalState.getMat();
    CV_Assert(stateMat.type() == CV_64FC1 && stateMat.rows == 1 && stateMat.cols == 23);
    double* state = stateMat.ptr<double>();
    CV_Assert(state[0] == 2.);
    for (int i = 1; i < 23; ++i) CV_Assert(std::isfinite(state[i]));
    for (int i = 1; i <= 4; ++i)
        CV_Assert(state[i] >= INT_MIN && state[i] <= INT_MAX && state[i] == std::floor(state[i]));
    CV_Assert(state[21] > 0 && state[21] <= image.size().width && state[21] == std::floor(state[21]));
    CV_Assert(state[22] > 0 && state[22] <= image.size().height && state[22] == std::floor(state[22]));
    if (imageTimeSeconds <= state[5]) return false;
    Rect searchRect(static_cast<int>(state[1]), static_cast<int>(state[2]),
                    static_cast<int>(state[3]), static_cast<int>(state[4]));
    // Mark consumption before inference; callers invalidate the generation after an exception.
    state[5] = imageTimeSeconds;
    detail::TrackerBoxSmoothing smoothing(state + 6);
    const bool found = updateFrame(image, boundingBox, searchRect);
    if (found)
    {
        const int seedWidth = static_cast<int>(state[21]), seedHeight = static_cast<int>(state[22]);
        searchRect = vitConstrainBox(searchRect, seedWidth, seedHeight, image.size(), true);
        state[1] = searchRect.x; state[2] = searchRect.y;
        state[3] = searchRect.width; state[4] = searchRect.height;
        boundingBox = smoothing.apply(searchRect, imageTimeSeconds, image.size());
        // Edge smoothing may change aspect slightly. Reapply shape/ceiling only;
        // do not soften the already-limited area a second time.
        boundingBox = vitConstrainBox(boundingBox, seedWidth, seedHeight, image.size(), false);
    }
    else smoothing.missed();
    return found;
}

bool TrackerVitImpl::updateFrame(InputArray image_, Rect& boundingBoxRes, Rect& searchRect)
{
    Mat image = image_.getMat();
    CV_Assert(!image.empty() && image.dims == 2);
    CV_Assert(image.type() == CV_8UC3 || image.type() == CV_8UC4 || image.type() == CV_32FC3);
    CV_Assert(initialized); // Failed reinitialization must not leave a usable old template.
    Mat crop;
    int crop_size = crop_image(image, crop, searchRect, 4, cropBuffer, colorBuffer);
    preprocess(crop, searchBlob, searchSize);
    net.setInput(searchBlob, "search");
    std::vector<String> outputName = {"output1", "output2", "output3"};
    std::vector<Mat> outs;
    net.forward(outs, outputName);
    CV_Assert(outs.size() == 3);

    Mat conf_map = outs[0].reshape(0, {16, 16});
    Mat size_map = outs[1].reshape(0, {2, 16, 16});
    Mat offset_map = outs[2].reshape(0, {2, 16, 16});

    multiply(conf_map, hanningWindow, conf_map);

    double maxVal;
    Point maxLoc;
    minMaxLoc(conf_map, nullptr, &maxVal, nullptr, &maxLoc);
    tracking_score = static_cast<float>(maxVal);

    if (tracking_score >= tracking_score_threshold) {
        float cx = (maxLoc.x + offset_map.at<float>(0, maxLoc.y, maxLoc.x)) / 16;
        float cy = (maxLoc.y + offset_map.at<float>(1, maxLoc.y, maxLoc.x)) / 16;
        float w = size_map.at<float>(0, maxLoc.y, maxLoc.x);
        float h = size_map.at<float>(1, maxLoc.y, maxLoc.x);

        updateLastRect(cx, cy, w, h, crop_size, searchRect);
        boundingBoxRes = searchRect;
        return true;
    } else {
        return false;
    }
}

float TrackerVitImpl::getTrackingScore()
{
    return tracking_score;
}

Ptr<TrackerVit> TrackerVit::create(const TrackerVit::Params& parameters)
{
    return makePtr<TrackerVitImpl>(parameters);
}

Ptr<TrackerVit> TrackerVit::create(const dnn::Net& model, Scalar meanvalue, Scalar stdvalue, float tracking_score_threshold)
{
    return makePtr<TrackerVitImpl>(model, meanvalue, stdvalue, tracking_score_threshold);
}

#else  // OPENCV_HAVE_DNN
Ptr<TrackerVit> TrackerVit::create(const TrackerVit::Params& parameters)
{
    CV_UNUSED(parameters);
    CV_Error(Error::StsNotImplemented, "to use vittrack, the tracking module needs to be built with opencv_dnn !");
}
#endif  // OPENCV_HAVE_DNN
}
