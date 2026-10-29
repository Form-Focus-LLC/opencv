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

std::vector<Mat> TrackerSamplerCSC::sampleImage(const Mat& img, int x, int y, int w, int h, float inrad, float outrad, int maxnum)
{
    std::vector<Mat> samples;
    sampleImageInto(rng, img, x, y, w, h, inrad, outrad, maxnum, samples);
    return samples;
}
}}}  // namespace cv::detail::tracking
