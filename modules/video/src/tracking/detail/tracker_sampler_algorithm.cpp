// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "../../precomp.hpp"
#include "opencv2/video/detail/tracking.detail.hpp"

namespace cv {
namespace detail {
inline namespace tracking {

TrackerSamplerAlgorithm::~TrackerSamplerAlgorithm()
{
    // nothing
}

/* Candidate sampling shared by sampling() and the legacy sampleImage().
 *
 * Writes the accepted ROI headers into `out`, reusing its capacity, instead of
 * materializing one Mat header per candidate position (up to ~10k headers for
 * the negative ring) and shrinking afterwards. The candidate scan order, the
 * float arithmetic, and the RNG consumption are identical to the original:
 * rng.uniform() is evaluated first for *every* candidate (also for rejected
 * ones), and the first `maxnum` accepted candidates are kept, which is exactly
 * what resize(min(i, maxnum)) used to retain. The produced Mats are ROI views
 * that share (and keep alive) the storage of `img`.
 */
static void sampleImageInto(RNG& rng, const Mat& img, int x, int y, int w, int h, float inrad, float outrad, int maxnum,
        std::vector<Mat>& out)
{
    // Reject invalid input before unsigned arithmetic or reserve/ROI construction.
    CV_CheckGE(maxnum, 0, "MIL sample limit must be nonnegative");
    CV_Assert(std::isfinite(inrad) && inrad >= 0 && inrad < INT_MAX / 4);
    CV_Assert(std::isfinite(outrad) && outrad >= 0);
    out.clear();
    if (w <= 0 || h <= 0 || w >= img.cols - 1 || h >= img.rows - 1 ||
        x < 0 || y < 0 || x > img.cols - w || y > img.rows - h)
        return;
    int rowsz = img.rows - h - 1;
    int colsz = img.cols - w - 1;
    float inradsq = inrad * inrad;
    float outradsq = outrad * outrad;
    double dist;

    uint minrow = max(0, (int)y - (int)inrad);
    uint maxrow = min((int)rowsz - 1, (int)y + (int)inrad);
    uint mincol = max(0, (int)x - (int)inrad);
    uint maxcol = min((int)colsz - 1, (int)x + (int)inrad);

    if (int(maxrow) < int(minrow) || int(maxcol) < int(mincol))
        return;
    const size_t candidates = size_t(maxrow - minrow + 1) * size_t(maxcol - mincol + 1);

    float prob = ((float)(maxnum)) / candidates;
    const size_t limit = maxnum > 0 ? (size_t)maxnum : 0;

    for (int r = minrow; r <= int(maxrow); r++)
        for (int c = mincol; c <= int(maxcol); c++)
        {
            dist = double(y - r) * (y - r) + double(x - c) * (x - c);
            if (float(rng.uniform(0.f, 1.f)) < prob && dist < inradsq && dist >= outradsq)
            {
                if (out.size() < limit)
                    out.push_back(img(Rect(c, r, w, h)));
            }
        }

}

TrackerSamplerCSC::Params::Params()
{
    initInRad = 3;
    initMaxNegNum = 65;
    searchWinSize = 25;
    trackInPosRad = 4;
    trackMaxNegNum = 65;
    trackMaxPosNum = 100000;
}

TrackerSamplerCSC::TrackerSamplerCSC(const TrackerSamplerCSC::Params& parameters)
    : params(parameters)
{
    mode = MODE_INIT_POS;
    rng = theRNG();
}

TrackerSamplerCSC::~TrackerSamplerCSC()
{
    // nothing
}

bool TrackerSamplerCSC::sampling(const Mat& image, const Rect& boundingBox, std::vector<Mat>& sample)
{
    CV_Assert(!image.empty());

    // Allocate headers during initialization, then retain them across updates.
    if (mode == MODE_INIT_POS && sample.capacity() < 4096)
        sample.reserve(4096);

    float inrad = 0;
    float outrad = 0;
    int maxnum = 0;

    switch (mode)
    {
    case MODE_INIT_POS:
        inrad = params.initInRad;
        sampleImageInto(rng, image, boundingBox.x, boundingBox.y, boundingBox.width, boundingBox.height, inrad, 0, 1000000, sample);
        break;
    case MODE_INIT_NEG:
        inrad = 2.0f * params.searchWinSize;
        outrad = 1.5f * params.initInRad;
        maxnum = params.initMaxNegNum;
        sampleImageInto(rng, image, boundingBox.x, boundingBox.y, boundingBox.width, boundingBox.height, inrad, outrad, maxnum, sample);
        break;
    case MODE_TRACK_POS:
        inrad = params.trackInPosRad;
        outrad = 0;
        maxnum = params.trackMaxPosNum;
        sampleImageInto(rng, image, boundingBox.x, boundingBox.y, boundingBox.width, boundingBox.height, inrad, outrad, maxnum, sample);
        break;
    case MODE_TRACK_NEG:
        inrad = 1.5f * params.searchWinSize;
        outrad = params.trackInPosRad + 5;
        maxnum = params.trackMaxNegNum;
        sampleImageInto(rng, image, boundingBox.x, boundingBox.y, boundingBox.width, boundingBox.height, inrad, outrad, maxnum, sample);
        break;
    case MODE_DETECT:
        if (params.searchWinSize <= 25 && detectionRadius > params.searchWinSize)
        {
            // Dense base disk plus a two-pixel outer grid. Even the full 50px
            // disk fits below 4096 candidates. Elliptical expansion follows the
            // motion axis in BOTH directions so a repetition can reverse.
            sample.clear();
            if (boundingBox.width <= 0 || boundingBox.height <= 0 || boundingBox.x < 0 || boundingBox.y < 0 ||
                boundingBox.width >= image.cols - 1 || boundingBox.height >= image.rows - 1 ||
                boundingBox.x > image.cols - boundingBox.width || boundingBox.y > image.rows - boundingBox.height)
                break;
            const double base = params.searchWinSize, radius = detectionRadius;
            const double length = norm(detectionDirection);
            const double ux = length > 1e-6 ? detectionDirection.x / length : 0.;
            const double uy = length > 1e-6 ? detectionDirection.y / length : 0.;
            const int edge = cvCeil(radius);
            const int right = std::min(image.cols - boundingBox.width - 2, boundingBox.x + edge);
            const int bottom = std::min(image.rows - boundingBox.height - 2, boundingBox.y + edge);
            for (int y = std::max(0, boundingBox.y - edge); y <= bottom; ++y)
                for (int x = std::max(0, boundingBox.x - edge); x <= right; ++x)
                {
                    const int dx = x - boundingBox.x, dy = y - boundingBox.y;
                    // Preserve the legacy dense sampler's RNG consumption, so
                    // merely widening detection does not randomize the later
                    // positive/negative training samples differently.
                    if (std::abs(dx) <= static_cast<int>(base) && std::abs(dy) <= static_cast<int>(base))
                        (void)rng.uniform(0.f, 1.f);
                    const double distance = double(dx) * dx + double(dy) * dy;
                    const bool inner = distance < base * base;
                    if (!inner)
                    {
                        if (dx % 2 || dy % 2 || distance >= radius * radius)
                            continue;
                        const double along = dx * ux + dy * uy;
                        const double across = dy * ux - dx * uy;
                        if (length > 1e-6 && along * along / (radius * radius) +
                            across * across / (base * base) >= 1.)
                            continue;
                    }
                    CV_Assert(sample.size() < 4096);
                    sample.emplace_back(image, Rect(x, y, boundingBox.width, boundingBox.height));
                }
            break;
        }
        inrad = params.searchWinSize;
        sampleImageInto(rng, image, boundingBox.x, boundingBox.y, boundingBox.width, boundingBox.height, inrad, 0, 1000000, sample);
        break;
    default:
        inrad = params.initInRad;
        sampleImageInto(rng, image, boundingBox.x, boundingBox.y, boundingBox.width, boundingBox.height, inrad, 0, 1000000, sample);
        break;
    }
    return false;
}

void TrackerSamplerCSC::setMode(int samplingMode)
{
    mode = samplingMode;
}

void TrackerSamplerCSC::setDetectionSearch(const float radius, const Point2f direction)
{
    CV_Assert(std::isfinite(radius) && radius > 0 &&
              std::isfinite(direction.x) && std::isfinite(direction.y));
    detectionRadius = std::max(params.searchWinSize, std::min(radius, 50.f));
    detectionDirection = direction;
}

std::vector<Mat> TrackerSamplerCSC::sampleImage(const Mat& img, int x, int y, int w, int h, float inrad, float outrad, int maxnum)
{
    std::vector<Mat> samples;
    sampleImageInto(rng, img, x, y, w, h, inrad, outrad, maxnum, samples);
    return samples;
}
}}}  // namespace cv::detail::tracking
