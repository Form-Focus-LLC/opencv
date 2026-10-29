// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_VIDEO_DETAIL_TRACKING_ONLINE_MIL_HPP
#define OPENCV_VIDEO_DETAIL_TRACKING_ONLINE_MIL_HPP

#include <limits>

namespace cv {
namespace detail {
inline namespace tracking {

//! @addtogroup tracking_detail
//! @{

//TODO based on the original implementation
//http://vision.ucsd.edu/~bbabenko/project_miltrack.shtml

class ClfOnlineStump;

class CV_EXPORTS ClfMilBoost
{
public:
    struct CV_EXPORTS Params
    {
        Params();
        int _numSel;
        int _numFeat;
        float _lRate;
    };

    ClfMilBoost();
    ~ClfMilBoost();
    void init(const ClfMilBoost::Params& parameters = ClfMilBoost::Params());
    void update(const Mat& posx, const Mat& negx);
    std::vector<float> classify(const Mat& x, bool logR = true);
    //! Same as classify(x, logR) but writes into a caller-owned vector (its capacity is reused).
    void classify(const Mat& x, std::vector<float>& res, bool logR = true);

    inline float sigmoid(float x)
    {
        return 1.0f / (1.0f + exp(-x));
    }

private:
    struct SortEntry
    {
        float _val;
        int _ind;
    };

    uint _numsamples;
    ClfMilBoost::Params _myParams;
    std::vector<int> _selectors;
    std::vector<Ptr<ClfOnlineStump> > _weakclf;
    uint _counter;

    /* Per-instance training/classification scratch (formerly per-call
     * vectors, and a function-local static Hpos/Hneg shared by every booster
     * in the process). Only meaningful during one update()/classify() call;
     * capacity follows the largest sample count seen. */
    std::vector<float> _Hpos, _Hneg;
    std::vector<float> _pospred, _negpred;  // [weak classifier][sample], flattened
    std::vector<float> _poslikl, _neglikl, _likl;
    std::vector<int> _order;
    std::vector<SortEntry> _sortScratch;
    std::vector<float> _tr;
    std::vector<float> _sqdev;  // [weak classifier][sample]: one disjoint slice per stump
};

class ClfOnlineStump
{
public:
    float _mu0, _mu1, _sig0, _sig1;
    float _q;
    int _s;
    float _log_n1, _log_n0;
    float _e1, _e0;
    float _lRate;

    ClfOnlineStump();
    ClfOnlineStump(int ind);
    void init();
    void update(const Mat& posx, const Mat& negx, const cv::Mat_<float>& posw = cv::Mat_<float>(), const cv::Mat_<float>& negw = cv::Mat_<float>());
    bool classify(const Mat& x, int i);
    float classifyF(const Mat& x, int i);
    std::vector<float> classifySetF(const Mat& x);
    //! Same as classifySetF(x) but writes x.rows values to res.
    void classifySetF(const Mat& x, float* res);

private:
    friend class ClfMilBoost;
    // update() body; `scratch` must hold max(posx.rows, negx.rows) floats.
    void updateWithScratch(const Mat& posx, const Mat& negx, float* scratch);
    float meanSquaredDeviation(const Mat& x, float mu, float* scratch);

    bool _trained;
    int _ind;
    std::vector<float> _sqdev;  // scratch for direct update() calls only
};

//! @}

}}}  // namespace cv::detail::tracking

#endif
