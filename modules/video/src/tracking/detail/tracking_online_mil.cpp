// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "../../precomp.hpp"
#include "tracking_online_mil.hpp"

namespace cv {
namespace detail {
inline namespace tracking {

#define sign(s) ((s > 0) ? 1 : ((s < 0) ? -1 : 0))

/* sort_order_des() (ascending order of v, original indices in order) with
 * caller-owned scratch. The element sequence, the comparator (ascending _val)
 * and std::sort are the same as before, so the resulting permutation is
 * identical; only the temporary storage is reused. */
template <class Entry>
static bool CompareSortEntry(const Entry& i, const Entry& j)
{
    return i._val < j._val;
}

template <class Entry>
static void sort_order_des(std::vector<float>& v, std::vector<int>& order, std::vector<Entry>& v2)
{
    uint n = (uint)v.size();
    v2.resize(n);
    order.resize(n);
    for (uint i = 0; i < n; i++)
    {
        v2[i]._ind = i;
        v2[i]._val = v[i];
    }
    std::sort(v2.begin(), v2.end(), CompareSortEntry<Entry>);
    for (uint i = 0; i < n; i++)
    {
        order[i] = v2[i]._ind;
        v[i] = v2[i]._val;
    }
}

//implementations for strong classifier

ClfMilBoost::Params::Params()
{
    _numSel = 50;
    _numFeat = 250;
    _lRate = 0.85f;
}

ClfMilBoost::ClfMilBoost()
    : _numsamples(0)
    , _counter(0)
{
    _myParams = ClfMilBoost::Params();
    _numsamples = 0;
}

ClfMilBoost::~ClfMilBoost()
{
    _selectors.clear();
    _weakclf.clear();
}

void ClfMilBoost::init(const ClfMilBoost::Params& parameters)
{
    CV_Assert(parameters._numFeat > 0 && parameters._numSel > 0 &&
              parameters._numSel <= parameters._numFeat);
    // Build replacements before changing ownership; repeated init and allocation
    // failures must not leak the existing stumps or leave dangling entries.
    std::vector<Ptr<ClfOnlineStump> > replacement;
    replacement.reserve(parameters._numFeat);
    for (int k = 0; k < parameters._numFeat; ++k)
    {
        Ptr<ClfOnlineStump> stump = makePtr<ClfOnlineStump>(k);
        stump->_lRate = parameters._lRate;
        replacement.push_back(stump);
    }
    _weakclf.swap(replacement);
    _selectors.clear();
    _myParams = parameters;
    _numsamples = 0;

    //_ftrs = Ftr::generate( _myParams->_ftrParams, _myParams->_numFeat );
    // if( params->_storeFtrHistory )
    //  Ftr::toViz( _ftrs, "haarftrs" );
    _counter = 0;
}

void ClfMilBoost::update(const Mat& posx, const Mat& negx)
{
    CV_Assert(!_weakclf.empty() && posx.type() == CV_32FC1 && negx.type() == CV_32FC1);
    CV_Assert(posx.rows > 0 && negx.rows > 0 &&
              posx.cols == _myParams._numFeat && negx.cols == _myParams._numFeat);
    int numneg = negx.rows;
    int numpos = posx.rows;

    // compute ftrs
    //if( !posx.ftrsComputed() )
    //  Ftr::compute( posx, _ftrs );
    //if( !negx.ftrsComputed() )
    //  Ftr::compute( negx, _ftrs );

    // initialize H
    _Hpos.assign(posx.rows, 0.0f);
    _Hneg.assign(negx.rows, 0.0f);

    _selectors.clear();
    const size_t numWeak = _weakclf.size();
    _pospred.resize(numWeak * (size_t)numpos);
    _negpred.resize(numWeak * (size_t)numneg);
    float* const pospred = _pospred.data();  // row w: predictions of weak clf w
    float* const negpred = _negpred.data();
    float* const Hpos = _Hpos.data();
    float* const Hneg = _Hneg.data();

    // Squared-deviation scratch: weak classifier m only touches slice m, so
    // the (optionally parallel) loop below stays race-free.
    const size_t sliceSize = (size_t)std::max(std::max(numpos, numneg), 0);
    if (_sqdev.size() < numWeak * sliceSize)
        _sqdev.resize(numWeak * sliceSize);
    float* const sqdev = _sqdev.data();

    // train all weak classifiers without weights
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (int m = 0; m < _myParams._numFeat; m++)
    {
        _weakclf[m]->updateWithScratch(posx, negx, sqdev + (size_t)m * sliceSize);
        _weakclf[m]->classifySetF(posx, pospred + (size_t)m * numpos);
        _weakclf[m]->classifySetF(negx, negpred + (size_t)m * numneg);
    }

    // pick the best features
    for (int s = 0; s < _myParams._numSel; s++)
    {

        // compute errors/likl for all weak clfs
        _poslikl.assign(numWeak, 1.0f);
        _neglikl.assign(numWeak, 0.0f);
        _likl.assign(numWeak, 0.0f);
        float* const poslikl = _poslikl.data();
        float* const neglikl = _neglikl.data();
        float* const likl = _likl.data();
#ifdef _OPENMP
#pragma omp parallel for
#endif
        for (int w = 0; w < (int)numWeak; w++)
        {
            const float* const wpos = pospred + (size_t)w * numpos;
            const float* const wneg = negpred + (size_t)w * numneg;
            float lll = 1.0f;
            for (int j = 0; j < numpos; j++)
                lll *= (1 - sigmoid(Hpos[j] + wpos[j]));
            poslikl[w] = (float)-log(1 - lll + 1e-5);

            lll = 0.0f;
            for (int j = 0; j < numneg; j++)
                lll += (float)-log(1e-5f + 1 - sigmoid(Hneg[j] + wneg[j]));
            neglikl[w] = lll;

            likl[w] = poslikl[w] / numpos + neglikl[w] / numneg;
        }

        // pick best weak clf
        sort_order_des(_likl, _order, _sortScratch);

        // find best weakclf that isn't already included
        for (uint k = 0; k < _order.size(); k++)
            if (std::count(_selectors.begin(), _selectors.end(), _order[k]) == 0)
            {
                _selectors.push_back(_order[k]);
                break;
            }

            // update H = H + h_m
        const float* const selpos = pospred + (size_t)_selectors[s] * numpos;
        const float* const selneg = negpred + (size_t)_selectors[s] * numneg;
#ifdef _OPENMP
#pragma omp parallel for
#endif
        for (int k = 0; k < posx.rows; k++)
            Hpos[k] += selpos[k];
#ifdef _OPENMP
#pragma omp parallel for
#endif
        for (int k = 0; k < negx.rows; k++)
            Hneg[k] += selneg[k];
    }

    //if( _myParams->_storeFtrHistory )
    //for ( uint j = 0; j < _selectors.size(); j++ )
    // _ftrHist( _selectors[j], _counter ) = 1.0f / ( j + 1 );

    _counter++;
    /* */
    return;
}

std::vector<float> ClfMilBoost::classify(const Mat& x, bool logR)
{
    std::vector<float> res;
    classify(x, res, logR);
    return res;
}

void ClfMilBoost::classify(const Mat& x, std::vector<float>& res, bool logR)
{
    int numsamples = x.rows;
    res.assign(numsamples, 0.0f);
    _tr.resize(numsamples);
    float* const tr = _tr.data();

    for (uint w = 0; w < _selectors.size(); w++)
    {
        _weakclf[_selectors[w]]->classifySetF(x, tr);
#ifdef _OPENMP
#pragma omp parallel for
#endif
        for (int j = 0; j < numsamples; j++)
        {
            res[j] += tr[j];
        }
    }

    // return probabilities or log odds ratio
    if (!logR)
    {
#ifdef _OPENMP
#pragma omp parallel for
#endif
        for (int j = 0; j < (int)res.size(); j++)
        {
            res[j] = sigmoid(res[j]);
        }
    }
}

//implementations for weak classifier

ClfOnlineStump::ClfOnlineStump()
    : _mu0(0), _mu1(0), _sig0(0), _sig1(0)
    , _q(0)
    , _s(0)
    , _log_n1(0), _log_n0(0)
    , _e1(0), _e0(0)
    , _lRate(0)
{
    _trained = false;
    _ind = -1;
    init();
}

ClfOnlineStump::ClfOnlineStump(int ind)
    : _mu0(0), _mu1(0), _sig0(0), _sig1(0)
    , _q(0)
    , _s(0)
    , _log_n1(0), _log_n0(0)
    , _e1(0), _e0(0)
    , _lRate(0)
{
    _trained = false;
    _ind = ind;
    init();
}
void ClfOnlineStump::init()
{
    _mu0 = 0;
    _mu1 = 0;
    _sig0 = 1;
    _sig1 = 1;
    _lRate = 0.85f;
    _trained = false;
}

void ClfOnlineStump::update(const Mat& posx, const Mat& negx, const Mat_<float>& /*posw*/, const Mat_<float>& /*negw*/)
{
    const size_t n = (size_t)std::max(std::max(posx.rows, negx.rows), 0);
    if (_sqdev.size() < n)
        _sqdev.resize(n);
    updateWithScratch(posx, negx, _sqdev.data());
}

void ClfOnlineStump::updateWithScratch(const Mat& posx, const Mat& negx, float* scratch)
{
    //std::cout << " ClfOnlineStump::update" << _ind << std::endl;
    float posmu = 0.0, negmu = 0.0;
    if (posx.cols > 0)
        posmu = float(mean(posx.col(_ind))[0]);
    if (negx.cols > 0)
        negmu = float(mean(negx.col(_ind))[0]);

    if (_trained)
    {
        if (posx.cols > 0)
        {
            _mu1 = (_lRate * _mu1 + (1 - _lRate) * posmu);
            _sig1 = _lRate * _sig1 + (1 - _lRate) * meanSquaredDeviation(posx, _mu1, scratch);
        }
        if (negx.cols > 0)
        {
            _mu0 = (_lRate * _mu0 + (1 - _lRate) * negmu);
            _sig0 = _lRate * _sig0 + (1 - _lRate) * meanSquaredDeviation(negx, _mu0, scratch);
        }

        _q = (_mu1 - _mu0) / 2;
        _s = sign(_mu1 - _mu0);
        _log_n0 = std::log(float(1.0f / pow(_sig0, 0.5f)));
        _log_n1 = std::log(float(1.0f / pow(_sig1, 0.5f)));
        //_e1 = -1.0f/(2.0f*_sig1+1e-99f);
        //_e0 = -1.0f/(2.0f*_sig0+1e-99f);
        _e1 = -1.0f / (2.0f * _sig1 + std::numeric_limits<float>::min());
        _e0 = -1.0f / (2.0f * _sig0 + std::numeric_limits<float>::min());
    }
    else
    {
        _trained = true;
        if (posx.cols > 0)
        {
            _mu1 = posmu;
            cv::Scalar scal_mean, scal_std_dev;
            cv::meanStdDev(posx.col(_ind), scal_mean, scal_std_dev);
            _sig1 = float(scal_std_dev[0]) * float(scal_std_dev[0]) + 1e-9f;
        }

        if (negx.cols > 0)
        {
            _mu0 = negmu;
            cv::Scalar scal_mean, scal_std_dev;
            cv::meanStdDev(negx.col(_ind), scal_mean, scal_std_dev);
            _sig0 = float(scal_std_dev[0]) * float(scal_std_dev[0]) + 1e-9f;
        }

        _q = (_mu1 - _mu0) / 2;
        _s = sign(_mu1 - _mu0);
        _log_n0 = std::log(float(1.0f / pow(_sig0, 0.5f)));
        _log_n1 = std::log(float(1.0f / pow(_sig1, 0.5f)));
        //_e1 = -1.0f/(2.0f*_sig1+1e-99f);
        //_e0 = -1.0f/(2.0f*_sig0+1e-99f);
        _e1 = -1.0f / (2.0f * _sig1 + std::numeric_limits<float>::min());
        _e0 = -1.0f / (2.0f * _sig0 + std::numeric_limits<float>::min());
    }
}

bool ClfOnlineStump::classify(const Mat& x, int i)
{
    float xx = x.at<float>(i, _ind);
    double log_p0 = (xx - _mu0) * (xx - _mu0) * _e0 + _log_n0;
    double log_p1 = (xx - _mu1) * (xx - _mu1) * _e1 + _log_n1;
    return log_p1 > log_p0;
}

float ClfOnlineStump::classifyF(const Mat& x, int i)
{
    float xx = x.at<float>(i, _ind);
    double log_p0 = (xx - _mu0) * (xx - _mu0) * _e0 + _log_n0;
    double log_p1 = (xx - _mu1) * (xx - _mu1) * _e1 + _log_n1;
    return float(log_p1 - log_p0);
}

/* float(mean((x.col(_ind) - mu).mul(x.col(_ind) - mu))[0]) without the two
 * temporary matrices. The element-wise subtraction and product are single
 * IEEE float operations exactly as cv::add / cv::multiply produce them, and
 * the reduction is still cv::mean over a continuous n x 1 CV_32F matrix, so
 * the summation order (and therefore the result) is unchanged. */
float ClfOnlineStump::meanSquaredDeviation(const Mat& x, float mu, float* scratch)
{
    const int n = x.rows;
    if (x.type() != CV_32FC1 || x.dims != 2 || n <= 0 || !scratch)
    {
        cv::Mat diff = x.col(_ind) - mu;
        return float(mean(diff.mul(diff))[0]);
    }
    for (int i = 0; i < n; i++)
    {
        const float d = x.at<float>(i, _ind) - mu;
        scratch[i] = d * d;
    }
    return float(mean(Mat(n, 1, CV_32FC1, scratch))[0]);
}

inline void ClfOnlineStump::classifySetF(const Mat& x, float* res)
{
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (int k = 0; k < x.rows; k++)
    {
        res[k] = classifyF(x, k);
    }
}

inline std::vector<float> ClfOnlineStump::classifySetF(const Mat& x)
{
    std::vector<float> res(x.rows);
    classifySetF(x, res.data());
    return res;
}

}}}  // namespace cv::detail::tracking
