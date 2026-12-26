/***************************************************************************
        Copyright (C) 2002-2018 Kentaro Kitagawa
                           kitag@issp.u-tokyo.ac.jp

        This program is free software; you can redistribute it and/or
        modify it under the terms of the GNU General Public
        License as published by the Free Software Foundation; either
        version 2 of the License, or (at your option) any later version.

        You should have received a copy of the GNU General
        Public License and a list of authors along with this program;
        see the files COPYING and AUTHORS.
***************************************************************************/
//---------------------------------------------------------------------------
#include "analyzer.h"
#include "graph.h"
#include "autolctuner.h"
#include "relaydriver.h"
#include "ui_autolctunerform.h"

REGISTER_TYPE(XDriverList, AutoLCTuner, "NMR LC autotuner");

#include "nllsfit.h"
#include "rand.h"

//TODO tight couple calc.
//! Series LCR circuit. Additional R in series with a port.
class LCRFit {
public:
    LCRFit(double f0, double rl, bool tight_couple);
    LCRFit(const LCRFit &) = default;
    enum class TrustFunc {Gaussian = 0, Lorentzian = 1};
    void fit(const std::complex<double> *s11, unsigned int length, double fstart, double fstep, TrustFunc fit_func_type, bool fit_w_phase, bool randomize);
    void computeResidualError(const std::complex<double> *s11, unsigned int length, double fstart, double fstep, double omega0, double omega_trust, TrustFunc fit_func_type, bool fit_w_phase);
    double r1() const {return m_r1;} //!< R of LCR circuit
    double r2() const {return m_r2;} //!< R in series with a port.
    double c1() const {return m_c1;} //!< C of LCR circuit
    double c2() const {return m_c2;} //!< C in parallel to a port.
    void setCaps(double c1, double c2) {
        m_c1 = c1; m_c2 = c2;
    }
    double l1() const {return m_l1;} //!< Fixed value for L.
    double c1err() const {return m_c1_err;}
    double c2err() const {return m_c2_err;}
    double coupling() const {return rl(f0() * 2.0 * M_PI).imag();}
    double txLen() const {return m_txLen;}
    //! Checks if the R_L appears on the upper half plane of Smith chart.
    bool isCouplingTight() const {return coupling() > 0;}
    double residualError() const {return m_resErr;}

    //! The fitted circuit, whose formulas this fit uses (one copy of them,
    //! shared with the searches in lctunersearch.h).
    lctuner::Circuit circuit() const {
        lctuner::Circuit c;
        c.r1 = r1(); c.r2 = r2(); c.l1 = l1(); c.c1 = c1(); c.c2 = c2();
        c.c1err = c1err(); c.c2err = c2err();
        return c;
    }
    //! Resonance freq.
    double f0() const {return circuit().f0();}
    double f0err() const {
        double v = 0.0;
        LCRFit lcr( *this);
        lcr.m_c1 += c1err();
        v += std::norm(lcr.f0() - f0());
        lcr.m_c1 = m_c1;
        lcr.m_c2 += c2err();
        v += std::norm(lcr.f0() - f0());
        return sqrt(v);
    }
    double qValue() const {
        return 2 * M_PI * f0() * l1() / r1();
    }
    //! Reflection
    std::complex<double> rl(double omega, std::complex<double> zlcr1_inv) const {
        return circuit().rl(omega, zlcr1_inv);
    }
    std::complex<double> rl(double omega) const {
        return rl(omega, 1.0 / zlcr1(omega));
    }
    double rlerr(double omega) const {
        double v = 0.0;
        LCRFit lcr( *this);
        lcr.m_c1 += c1err();
        v += std::norm(lcr.rl(omega) - rl(omega));
        lcr.m_c1 = m_c1;
        lcr.m_c2 += c2err();
        v += std::norm(lcr.rl(omega) - rl(omega));
        return sqrt(v);
    }
    //! Error of the dip depth, |RL| at the model's own resonance.  Not
    //! rlerr(2 pi f0()): at a fixed frequency a C error mostly moves the
    //! resonance, which for a sharp dip changes |RL| far more than the depth.
    double rlminerr() const {
        double rl0 = std::abs(rl(2.0 * M_PI * f0()));
        double v = 0.0;
        LCRFit lcr( *this);
        lcr.m_c1 += c1err();
        v += std::norm(std::abs(lcr.rl(2.0 * M_PI * lcr.f0())) - rl0);
        lcr.m_c1 = m_c1;
        lcr.m_c2 += c2err();
        v += std::norm(std::abs(lcr.rl(2.0 * M_PI * lcr.f0())) - rl0);
        return sqrt(v);
    }
    //! The C1 and C2 that make RL exactly 0 at \a target_freq, in closed
    //! form (lctuner::Circuit::matchingCaps()).  That replaced 100 rounds of
    //! the fixed-point iteration below, which at high Q stopped short of the
    //! match (perfect motors would still have needed a second step at Q 1000)
    //! and, converged, plateaued between -34 and -44 dB in a model, its C1
    //! equation being the resonance rather than the match.
    std::pair<double, double> tuneCaps(double target_freq) const {
        double c1, c2;
        if(circuit().matchingCaps(target_freq, c1, c2))
            return {c1, c2};
        //No physical match in this circuit: the nearest the iteration gets.
        return tuneCapsInternal(target_freq, 0.0, isCouplingTight());
    }
    void setTunedCaps(double target_freq, double target_rl, bool tight_couple) {
        std::tie(m_c1, m_c2) = tuneCapsInternal(target_freq, target_rl, tight_couple);
        m_tightCouple = tight_couple;
    }
private:
    double rlpow(double omega) const {
        return std::abs(rl(omega));
    }
    std::complex<double> zlcr1(double omega) const {return circuit().zlcr1(omega);}
    //a weight during the fit.
    double isigma(double domega, double omega_trust, TrustFunc fit_func_type) const {
        if (fit_func_type == TrustFunc::Gaussian)
            return sqrt(exp( -std::norm(domega / (omega_trust)) / 2.0) / (sqrt(2 * M_PI)  * omega_trust));
        else
            return sqrt(1.0 / (M_PI * omega_trust * (1.0 + std::norm(domega / (omega_trust)))));
    }
    void inferTXLength(const std::complex<double> *s11, unsigned int length,
                       double fstart, double fstep, double f0, double trust_area);
    std::pair<double, double> tuneCapsInternal(double target_freq, double target_rl0, bool tight_couple) const;
    double m_r1, m_r2, m_l1;
    double m_c1, m_c2;
    double m_c1_err, m_c2_err;
    double m_resErr;
    double m_txLen; //[m]
    double m_omega_trust_scale = 1.5;
    bool m_tightCouple;
    static constexpr double phase_change_per_meter_freq = -2.0 * M_PI / (3e8 * 0.7) * 2 * 2; //round-trip.
};

std::pair<double, double> LCRFit::tuneCapsInternal(double f1, double target_rl, bool tight_couple) const {
    LCRFit nlcr( *this);
    double omega = 2 * M_PI * f1;
    double omegasq = pow(2 * M_PI * f1, 2.0);
    for(int it = 0; it < 100; ++it) {
         //self-consistent eq. to fix resonant freq.
        nlcr.m_c1 = 1.0 / omegasq / (nlcr.l1() - nlcr.c2() /  (1/ pow(50.0 + nlcr.r2(), 2.0) + omegasq * nlcr.c2() * nlcr.c2()));
         //self-consistent eq. to fix rl.
        auto zlcr1_inv = 1.0 / nlcr.zlcr1(omega);
        auto rl1 = nlcr.rl(omega, zlcr1_inv);
        if(tight_couple * rl1.imag() < 0)
            rl1 *= -1; //forces tightness/looseness.
        rl1 = target_rl * rl1 / std::abs(rl1); //rearranges |RL|, leaving a phase.
        auto target_zlinv = 1.0 / (100.0 / (1.0 - rl1) - 50.0 - r2());
        nlcr.m_c2 = std::imag(target_zlinv - zlcr1_inv) / omega;
    }
    return {nlcr.m_c1, nlcr.m_c2};
}

LCRFit::LCRFit(double init_f0, double init_rl, bool tight_couple) {
    double fres = init_f0;
    for(int it = 0; it < 2; ++it) {
        m_l1 = 50.0 / (2.0 * M_PI * fres);
        m_c1 = 1.0 / 50.0 / (2.0 * M_PI * fres);
        m_c2 = m_c1 * 10;
        double q = 30;
        m_r1 = 2.0 * M_PI * fres * l1() / q;
        m_r2 = 1.0;
        setTunedCaps(init_f0, 0.0, tight_couple);
        fres = f0();
    }
    setTunedCaps(init_f0, init_rl, tight_couple);
    m_c1_err = m_c1 * 0.1; m_c2_err = m_c2 * 0.1;
//    double omega = 2 * M_PI * init_f0;
//    fprintf(stderr, "Target (%.4g, %.2g) -> (%.4g, %.2g)\n", init_f0, init_rl, f0(), std::abs(rl(omega)));
}

void
LCRFit::computeResidualError(const std::complex<double> *s11, unsigned int length,
    double fstart, double fstep, double omega0, double omega_trust, TrustFunc fit_func_type, bool fit_w_phase) {
    double x = 0.0;
    double freq = fstart;
    double wsqrt_norm = sqrt(2.0 * M_PI * fstep);
    double ph_per_f = phase_change_per_meter_freq * m_txLen;
    for(size_t i = 0; i < length; ++i) {
        double omega = 2 * M_PI * freq;
        x += (fit_w_phase ? std::norm(s11[i] - rl(omega) * std::polar(1.0, ph_per_f * freq)) : std::norm(std::abs(s11[i]) - rlpow(omega)))
            * pow(isigma(omega - omega0, omega_trust, fit_func_type), 2.0);
        freq += fstep;
    }
    m_resErr = sqrt(x * wsqrt_norm * wsqrt_norm / length);
}

void
LCRFit::inferTXLength(const std::complex<double> *s11, unsigned int length,
                      double fstart, double fstep, double f0, double trust_area) {
    double d = trust_area / f0;
    long a = lrint((f0 * std::max(0.75, (1 - d)) - fstart) / fstep);
    a = std::max(0L, std::min((long)length - 1L, a));
    long b = lrint((f0 * std::max(1.2, (1 + d)) - fstart) / fstep);
    b = std::max(0L, std::min((long)length - 1L, b));
    if(b <= a) {
        //Both ends clamped onto one point: f0 is off the sweep, and there is no
        //span to read a phase slope over (it divided by f2 - f1 == 0).
        m_txLen = 0.0;
        return;
    }
    double phase_chg = std::arg(s11[b] / s11[a]);
    double f1 = a * fstep + fstart;
    double f2 = b * fstep + fstart;
    //The circuit's own phase change between the two points, which the cable's
    //is what remains after.  It was the magnitude ratio, subtracted from a
    //phase.  \sa computeResidualError() for the model this inverts.
    phase_chg -= std::arg(rl(2.0 * M_PI * f2) / rl(2.0 * M_PI * f1));
    m_txLen = std::max(0.0, phase_chg / phase_change_per_meter_freq) / (f2 - f1);
}

void
LCRFit::fit(const std::complex<double> *s11, unsigned int length,
    double fstart, double fstep, TrustFunc fit_func_type, bool fit_w_phase, bool randomize) {
    m_resErr = 1.0;
    LCRFit lcr_orig( *this);
    double f0org = lcr_orig.f0();
    double omega0org = 2.0 * M_PI * f0org;
    double rl_orig = std::abs(lcr_orig.rl(omega0org));
    double coupling_orig = lcr_orig.coupling();
    double omega_trust;
    auto eval_omega_trust = [&](double q){
        double omega_avail = 2.0 * M_PI * std::min(f0org - fstart, fstart + fstep * length - f0org);
        return std::min(omega0org / q * 2, omega_avail / 2);
    };
    double max_q = f0org / fstep / 2;

    //Computes squares and differentials.
    auto func_template = [&s11, this, &fstart, fstep, omega0org, &omega_trust, fit_func_type]
        (bool fit_w_phase, const double*params, size_t n, size_t p, double *f, std::vector<double *> &df) -> bool {
        m_r1 = params[0];
        if(p >= 2) m_c2 = params[1];
        if(p >= 3) m_c1 = fabs(params[2]);
        if(p >= 4) m_r2 = params[3];
        if(p >= 5) {
            assert(fit_w_phase);
            m_txLen = params[4];
        }

        constexpr double DR1 = 1e-3, DR2 = 1e-3, DC1 = 1e-15, DC2 = 1e-15;
        LCRFit plusDR1( *this), plusDR2( *this), plusDC1( *this), plusDC2( *this);
        plusDR1.m_r1 += DR1;
        plusDR2.m_r2 += DR2;
        plusDC1.m_c1 += DC1;
        plusDC2.m_c2 += DC2;
        std::pair<LCRFit&, double> lcrdas[] = {{plusDR1, DR1}, {plusDC2, DC2}, {plusDC1, DC1}, {plusDR2, DR2}};
        double freq = fstart;
        double wsqrt_norm = sqrt(2.0 * M_PI * fstep);
        double ph_per_f = phase_change_per_meter_freq * m_txLen;
        for(size_t i = 0; i < n;) {
            double omega = 2 * M_PI * freq;
            double wsqrt = isigma(omega - omega0org, omega_trust, fit_func_type);
            wsqrt *= wsqrt_norm;
            if(fit_w_phase) {
                auto rot = std::polar(1.0, -ph_per_f * freq);
                auto z = rl(omega);
                if(f) {
                    auto dy = (z - s11[i / 2] * rot) * wsqrt;
                    f[i] = dy.real();
                    f[i + 1] = dy.imag();
                }
                else {
                    unsigned int j = 0;
                    for(auto &&y: lcrdas) {
                        auto dyda = (y.first.rl(omega) - z) / y.second * wsqrt;
                        df[j][i] = dyda.real();
                        df[j][i + 1] = dyda.imag();
                        ++j;
                        if(j >= p) break;
                    }
                    if(p >= 5) {
                        auto dyda = -std::complex<double>(0.0, -phase_change_per_meter_freq * freq) * s11[i / 2] * rot * wsqrt;
                        df[4][i] = dyda.real();
                        df[4][i + 1] = dyda.imag();
                    }
                }
                i += 2;
            }
            else {
                double rlpow0 = rlpow(omega);
                if(f) {
                    f[i] = (rlpow0 - std::abs(s11[i])) * wsqrt;
                }
                else {
                    unsigned int j = 0;
                    for(auto &&y: lcrdas) {
                        df[j][i] = (y.first.rlpow(omega) - rlpow0) / y.second * wsqrt;
                        ++j;
                        if(j >= p) break;
                    }
                }
                ++i;
            }
            freq += fstep;
        }
        return true;
    };
    using namespace std::placeholders;
    auto func_abs = std::bind(func_template, false, _1, _2, _3, _4, _5);
    auto func = std::bind(func_template, fit_w_phase, _1, _2, _3, _4, _5);

    double residualerr = 1.0;
    int it_best = 0.0;
    NonLinearLeastSquare nlls;
    auto start = XTime::now();
    for(int retry = 0;; retry++) {
        if(XTime::now() - start > 3.0) {
            fprintf(stderr, "Fitting has not converged.\n");
            break; //better fit cannot be expected anymore.
        }
        if((retry > 3) && (residualerr < 1e-3))
            break; //enough good
//        if((retry == 2) && (residualerr < 1e-3) && !randomize)
//            break; //enough good and initial values were already good.
        if((retry % 2 == 1) && (randomize)) {
            *this = LCRFit(f0org, rl_orig, coupling_orig > 0.0);
            double q = pow(10.0, randMT19937() * log10(max_q)) + 2;
            m_r1 = 2.0 * M_PI * f0org * l1() / q;
            m_omega_trust_scale = pow(10.0, randMT19937() * 2)*0.001; //(retry % 8) / 6.0 * 2.0 + 0.5;
        }
        if((retry % 3 == 0) || (fabs(r2()) > 10) || (c1() < 0) || (c2() < 0) || (qValue() > max_q) || (qValue() < 2)) {
            fprintf(stderr, "Randomize anyway.\n");
            fprintf(stderr, "R1:%.3g, R2:%.3g, L:%.3g, C1:%.3g, C2:%.3g, Q:%.3g\n",
                    r1(), r2(), l1(),
                    c1(), c2(), qValue());
            randomize = true; //fitting diverged.
            continue;
        }
        omega_trust = eval_omega_trust(qValue()) * m_omega_trust_scale;
        if( !(omega_trust > 0)) {
            fprintf(stderr, "Too small omega trust.\n");
            continue; //less or nan
        }
        size_t fit_n_abs = length - 1;
        size_t fit_n = fit_n_abs;
        if(fit_w_phase) fit_n *= 2; //real and imag
        if(fit_n < 20) {
            fprintf(stderr, "Too small fit #.\n");
            continue;
        }
        auto nlls1 = NonLinearLeastSquare(func_abs, {m_r1, m_c2, m_c1, m_r2}, fit_n_abs, 50);
        m_r1 = fabs(nlls1.params()[0]);
        m_c2 = nlls1.params()[1];
        m_c1 = nlls1.params()[2];
        m_r2 = nlls1.params()[3];
        m_c2_err = nlls1.errors()[1];
        m_c1_err = nlls1.errors()[2];
        if(fit_w_phase) {
            inferTXLength(s11, length, fstart, fstep, f0org, (10.0 * randMT19937() + 1.0) / qValue() * f0org);
            //Fits in the Smith chart first.
            nlls1 = NonLinearLeastSquare(func, {m_r1, m_c2, m_c1, m_r2, m_txLen}, fit_n, 50);
            m_r1 = fabs(nlls1.params()[0]);
            m_c2 = nlls1.params()[1];
            m_c1 = nlls1.params()[2];
            m_r2 = nlls1.params()[3];
            m_txLen = nlls1.params()[4];
            nlls1 = NonLinearLeastSquare(func, {m_r1, m_c2, m_c1, m_r2}, fit_n);
            m_r1 = fabs(nlls1.params()[0]);
            m_c2 = nlls1.params()[1];
            m_c1 = nlls1.params()[2];
            m_r2 = nlls1.params()[3];
            m_c2_err = nlls1.errors()[1];
            m_c1_err = nlls1.errors()[2];
            fprintf(stderr, "Cable len = %.3g m.\n", m_txLen);
        }
        omega_trust = eval_omega_trust(4.0);
        computeResidualError(s11, length, fstart, fstep, omega0org, omega_trust, fit_func_type, false);
        double err = residualError();
        if( !fit_w_phase && (coupling() * coupling_orig < 0))
            err += 4.0 * sqrt( -coupling() * coupling_orig); //Adds cost for opposite coupling.
        if(retry == 0) {
            //Stores an error for the original fitting.
            residualerr = err;
            lcr_orig.m_resErr = err;
        }
        if(nlls1.isSuccessful() && (err < residualerr) && !std::isnan(f0err())) {
            residualerr  = err;
            nlls = std::move(nlls1);
            lcr_orig = *this;
            it_best = retry;
        }
        nlls1 = NonLinearLeastSquare(func_abs, {m_r1}, fit_n_abs);
        m_r1 = fabs(nlls1.params()[0]);
        nlls1 = NonLinearLeastSquare(func_abs, {m_r1, m_c2}, fit_n_abs);
        m_r1 = fabs(nlls1.params()[0]);
        m_c2 = nlls1.params()[1];
    }
    *this = lcr_orig;
    if(nlls.errors().size() == 5) {
        fprintf(stderr, "R1:%.3g+-%.2g, R2:%.3g+-%.2g, L:%.3g, C1:%.3g+-%.2g, C2:%.3g+-%.2g, len:%.2g\n",
                r1(), nlls.errors()[0], r2(), nlls.errors()[3], l1(),
                c1(), c1err(), c2(), c2err(),
                txLen());
    }
    else if(nlls.errors().size() == 4) {
        fprintf(stderr, "R1:%.3g+-%.2g, R2:%.3g+-%.2g, L:%.3g, C1:%.3g+-%.2g, C2:%.3g+-%.2g\n",
                r1(), nlls.errors()[0], r2(), nlls.errors()[3], l1(),
                c1(), c1err(), c2(), c2err());
    }
    else {
        fprintf(stderr, "R1:%.3g, R2:%.3g, L:%.3g, C1:%.3g, C2:%.3g\n",
                r1(), r2(), l1(),
                c1(), c2());
    }
    fprintf(stderr, "rms of residuals = %.3g, elapsed = %f ms & %d iterations.\n",
            residualError(), 1000.0 * (XTime::now() - start), it_best);
}

class XLCRPlot : public XFuncPlot {
public:
    XLCRPlot(const char *name, bool runtime, Transaction &tr, const shared_ptr<XGraph> &graph)
        : XFuncPlot(name, runtime, tr, graph), m_graph(graph)
    {}
    void setLCR(const shared_ptr<const LCRFit> &lcr) {
        {
            XScopedLock<XMutex> lock(m_lcrMutex);
            m_lcr = lcr;
        }
        if(auto graph = m_graph.lock()) {
            Snapshot shot( *graph);
            shot.talk(shot[ *graph].onUpdate(), graph.get());
        }
    }
    virtual double func(double mhz) const {
        shared_ptr<const LCRFit> lcr;
        {
            XScopedLock<XMutex> lock(m_lcrMutex);
            lcr = m_lcr;
        }
        if( !lcr) return 0.0;
        return 20.0 * log10(std::abs(lcr->rl(2.0 * M_PI * mhz * 1e6)));
    }
private:
    //Written by the analysis thread, read by the painter's: the pointer
    //itself is shared, so it is copied under a lock, never read in place.
    shared_ptr<const LCRFit> m_lcr;
    mutable XMutex m_lcrMutex;
    weak_ptr<XGraph> m_graph;
};
//---------------------------------------------------------------------------
XAutoLCTuner::XAutoLCTuner(const char *name, bool runtime,
    Transaction &tr_meas, const shared_ptr<XMeasure> &meas) :
    XSecondaryDriver(name, runtime, ref(tr_meas), meas),
        m_stm1(create<XItemNode<XDriverList, XMotorDriver> >("STM1", false, ref(tr_meas), meas->drivers(), false)),
        m_stm2(create<XItemNode<XDriverList, XMotorDriver> >("STM2", false, ref(tr_meas), meas->drivers(), false)),
        m_netana(create<XItemNode<XDriverList, XNetworkAnalyzer> >("NetworkAnalyzer", false, ref(tr_meas), meas->drivers(), true)),
        m_relayDriver(create<XItemNode<XDriverList, XMotorDriver, XRelayDriver> >("RelayDriver", false, ref(tr_meas), meas->drivers(), false)),
        m_tuning(create<XBoolNode>("Tuning", true)),
        m_succeeded(create<XBoolNode>("Succeeded", true)),
        m_target(create<XDoubleNode>("Target", true)),
        m_reflectionTargeted(create<XDoubleNode>("ReflectionTargeted", false)),
        m_reflectionRequired(create<XDoubleNode>("ReflectionRequired", false)),
        m_useSTM1(create<XBoolNode>("UseSTM1", false)),
        m_useSTM2(create<XBoolNode>("UseSTM2", false)),
        m_abortTuning(create<XTouchableNode>("AbortTuning", true)),
        m_status(create<XStringNode>("FitStatus", true)),
        m_backlushMinusTh(create<XDoubleNode>("BacklushMinusTh", false)),
        m_backlushPlusTh(create<XDoubleNode>("BacklushPlusTh", false)),
        m_timeMax(create<XIntNode>("TimeMax", false)),
        m_scanAssist(create<XBoolNode>("ScanAssist", false)),
        m_searchMode(create<XComboNode>("SearchMode", false, true)),
        m_origBackMax(create<XIntNode>("OrigBackMax", false)),
        m_fitFunc(create<XComboNode>("FitFunc", false, true)),
        m_backlashRecoveryFactor(create<XDoubleNode>("BacklashRecoveryFactor", false)),
        m_relaySettleTime(create<XIntNode>("RelaySettleTime", false)),
        m_l1(create<XStringNode>("L1", true)),
        m_r1(create<XStringNode>("R1", true)),
        m_r2(create<XStringNode>("R2", true)),
        m_c1(create<XStringNode>("C1", true)),
        m_c2(create<XStringNode>("C2", true)),
        m_addPresetAngles(create<XTouchableNode>("AddPresetAngles", true)),
        m_trustPresetAnglesInPercent(create<XDoubleNode>("TrustPresetAnglesInPercent", false)),
        m_descPresetAngles(create<XStringNode>("DescPresetAngles", false)),
        m_presetAutoSave(create<XBoolNode>("PresetAutoSave", false)),
        m_presetMaxRows(create<XUIntNode>("PresetMaxRows", false)),
        m_form(new FrmAutoLCTuner)  {
    connect(stm1());
    connect(stm2());
    connect(netana());

    m_form->setWindowTitle(i18n("NMR LC autotuner - ") + getLabel() );

    m_form->m_txtStatus->setReadOnly(true);
    m_conUIs = {
        xqcon_create<XQComboBoxConnector>(stm1(), m_form->m_cmbSTM1, ref(tr_meas)),
        xqcon_create<XQComboBoxConnector>(stm2(), m_form->m_cmbSTM2, ref(tr_meas)),
        xqcon_create<XQComboBoxConnector>(netana(), m_form->m_cmbNetAna, ref(tr_meas)),
        xqcon_create<XQComboBoxConnector>(relayDriver(), m_form->m_cmbRelayDriver, ref(tr_meas)),
        xqcon_create<XQLineEditConnector>(target(), m_form->m_edTarget),
        xqcon_create<XQLineEditConnector>(reflectionTargeted(), m_form->m_edReflectionTargeted),
        xqcon_create<XQLineEditConnector>(reflectionRequired(), m_form->m_edReflectionRequired),
        xqcon_create<XQButtonConnector>(m_abortTuning, m_form->m_btnAbortTuning),
        xqcon_create<XQLedConnector>(m_tuning, m_form->m_ledTuning),
        xqcon_create<XQLedConnector>(m_succeeded, m_form->m_ledSucceeded),
        xqcon_create<XQToggleButtonConnector>(m_useSTM1, m_form->m_ckbUseSTM1),
        xqcon_create<XQToggleButtonConnector>(m_useSTM2, m_form->m_ckbUseSTM2),
        xqcon_create<XQLineEditConnector>(backlushMinusTh(), m_form->m_edBacklushMinusTh),
        xqcon_create<XQLineEditConnector>(backlushPlusTh(), m_form->m_edBacklushPlusTh),
        xqcon_create<XQLineEditConnector>(timeMax(), m_form->m_edTimeMax),
        xqcon_create<XQToggleButtonConnector>(scanAssist(), m_form->m_ckbScanAssist),
        xqcon_create<XQComboBoxConnector>(searchMode(), m_form->m_cmbSearchMode, Snapshot( *m_searchMode)),
        xqcon_create<XQLineEditConnector>(relaySettleTime(), m_form->m_edRelaySettleTime),
        xqcon_create<XQLineEditConnector>(origBackMax(), m_form->m_edOrigBackMax),
        xqcon_create<XQComboBoxConnector>(fitFunc(), m_form->m_cmbFitFunc, Snapshot( *m_fitFunc)),
        xqcon_create<XQLineEditConnector>(backlashRecoveryFactor(), m_form->m_edBacklashRecoveryFactor),
        xqcon_create<XQLabelConnector>(m_l1, m_form->m_lblL1),
        xqcon_create<XQLabelConnector>(m_r1, m_form->m_lblR1),
        xqcon_create<XQLabelConnector>(m_r2, m_form->m_lblR2),
        xqcon_create<XQLabelConnector>(m_c1, m_form->m_lblC1),
        xqcon_create<XQLabelConnector>(m_c2, m_form->m_lblC2),
        xqcon_create<XQTextBrowserConnector>(descPresetAngles(), m_form->m_txtDescPresetAngles),
        xqcon_create<XQToggleButtonConnector>(m_presetAutoSave, m_form->m_ckbPresetAutoSave),
        xqcon_create<XQButtonConnector>(m_addPresetAngles, m_form->m_btnAddPresetAngles),
        xqcon_create<XQDoubleSpinBoxConnector>(m_trustPresetAnglesInPercent, m_form->m_dblTrustPresetAnglesInPercent),
    };

    iterate_commit([=](Transaction &tr){
        tr[ *m_tuning] = false;
        tr[ *m_succeeded] = false;
        tr[ *m_reflectionTargeted] = -20.0;
        tr[ *m_reflectionRequired] = -12.0;
        tr[ *m_useSTM1] = true;
        tr[ *m_useSTM2] = true;
        tr[ *m_backlushMinusTh] = 0.3;
        tr[ *m_backlushPlusTh] = 0.6;
        tr[ *m_timeMax] = 600; //10 min.
        tr[ *m_scanAssist] = false; //rotates an axis through; opt in.
        tr[ *m_searchMode].add({"Newton, both STMs", "Alternate STMs", "Servo, both STMs"});
        tr[ *m_searchMode] = 0;
        tr[ *m_origBackMax] = 2;
        tr[ *fitFunc()].add({"Abs.&Gaussian", "Abs.&Lorentzian", "Smith&Gaussian", "Smith&Lorentzian"});
        tr[ *m_fitFunc] = 3;
        tr[ *m_backlashRecoveryFactor] = 0.0;
        tr[ *m_relaySettleTime] = 1000; //[ms] see visualize().  500 proved
        //insufficient in the field (2026-07-31): the first pulses after a tune
        //cycle hit the still-switching external relay and the reflected spike
        //tripped the amplifier protection, which cut the drive level.
        tr[ *m_presetAutoSave] = false; //rewrites descPresetAngles(); opt in.
        tr[ *m_presetMaxRows] = 6;
        tr[ *abortTuning()].setUIEnabled(false);
        m_lsnOnTargetChanged = tr[ *m_target].onValueChanged().connectWeakly(
            shared_from_this(), &XAutoLCTuner::onTargetChanged);
        m_lsnOnAbortTouched = tr[ *m_abortTuning].onTouch().connectWeakly(
            shared_from_this(), &XAutoLCTuner::onAbortTuningTouched);
        m_lsnOnStatusOut = tr[ *m_status].onValueChanged().connectWeakly(
                    shared_from_this(), &XAutoLCTuner::onStatusChanged, Listener::FLAG_MAIN_THREAD_CALL);
        m_lsnOnAddPresetAngles = tr[ *m_addPresetAngles].onTouch().connectWeakly(
            shared_from_this(), &XAutoLCTuner::onAddPresetAnglesTouched);
    });
}
void
XAutoLCTuner::onStatusChanged(const Snapshot &shot, XValueNodeBase *) {
    if(shot[ *m_status].to_str().empty())
        m_form->m_txtStatus->clear();
    else
        m_form->m_txtStatus->append(shot[ *m_status].to_str());
}

XAutoLCTuner::~XAutoLCTuner() {
    iterate_commit([=](Transaction &tr){
        clearUIAndPlot(tr);
    });
}
void XAutoLCTuner::showForms() {
    m_form->resize(100,100); //avoids bug on Windows.
    showForm(m_form.get());
}
void XAutoLCTuner::onTargetChanged(const Snapshot &shot, XValueNodeBase *node) {
    Snapshot shot_this( *this);
    shared_ptr<XMotorDriver> stm1__ = shot_this[ *stm1()];
    shared_ptr<XMotorDriver> stm2__ = shot_this[ *stm2()];
    const shared_ptr<XMotorDriver> stms[] = {stm1__, stm2__};
    //Entry-side settle, symmetric with the exit-side wait in visualize().
    //Every caller turns the pulser off just before writing Target, but that
    //stops the pattern at a boundary: emission can continue for up to one
    //repetition period after the commit.  Flipping the relay to the VNA path
    //below while the tail is still transmitting is a hot switch -- the
    //reflected spike trips the amplifier protection, which cuts the drive
    //level in hardware (intermittent, observed 2026-07-31; the entry side had
    //no wait at all, which is why raising the exit-side settle did not cure it).
    {
        int settle_ms = shot_this[ *m_relaySettleTime];
        msecsleep((settle_ms > 0) ? settle_ms : 0);
    }
    for(auto &&stm: stms) {
        if(stm) {
            stm->iterate_commit([=](Transaction &tr){
                tr[ *stm->active()] = true; // Activate motor.
            });
            stm->iterate_commit([=](Transaction &tr){
                tr[ *stm->stopMotor()].touch();
            });
        }
    }

    routeRFRelays(shot_this, true);

    //Where this tune starts is the first place it can roll back to.  Until
    //something better was found, bestSTMValues still held the previous tune's
    //angles -- another frequency's -- or zeros on the first, and a rollback
    //before the first improvement drove the STMs there.
    std::array<double, 2> start_positions{{0.0, 0.0}};
    for(int i: {0, 1})
        if(stms[i])
            start_positions[i] = Snapshot( *stms[i])[ *stms[i]->position()->value()];

    iterate_commit([=](Transaction &tr){
        clearUIAndPlot(tr);

        tr[ *m_tuning] = true;
        tr[ *succeeded()] = false;
        tr[ *m_status] = "";

        tr[ *m_useSTM1].setUIEnabled(false);
        tr[ *m_useSTM2].setUIEnabled(false);
        tr[ *stm1()].setUIEnabled(false);
        tr[ *stm2()].setUIEnabled(false);
        tr[ *m_searchMode].setUIEnabled(false);
        tr[ *abortTuning()].setUIEnabled(true);

        tr[ *this].resetToFirstStage();
        tr[ *this].smallestRLAtF0 = 1.0;
        tr[ *this].smallestRLMin = 1.0;
        tr[ *this].bestSTMValues = start_positions;
        tr[ *this].iterationCount = 0;
        tr[ *this].timeSTMChanged = XTime::now();
        tr[ *this].started = XTime::now();
        tr[ *this].isTargetAbondoned = false;
        tr[ *this].residue_offset = 0;
        tr[ *this].taintedCount = 0;
        tr[ *this].sor = 1.0;
        tr[ *this].noImprovement = 0;
        tr[ *this].scanAxis = -1;
        tr[ *this].scanPoints.reset();
        tr[ *this].moveWatch = lctuner::MoveWatch();
    });

    shared_ptr<XNetworkAnalyzer> na__ = shot_this[ *netana()];
    if(na__) {
        shared_ptr<XLCRPlot> plot;
        na__->graph()->iterate_commit_if([&](Transaction &tr){
            plot = na__->graph()->plots()->create<XLCRPlot>(
                tr, "FittedCurve", true, tr, na__->graph());
            if( !plot)
                return false;
            tr[ *plot->label()] = i18n("Fitted Curve");
            tr[ *plot->axisX()] = tr.list(na__->graph()->axes())->at(0);
            tr[ *plot->axisY()] = tr.list(na__->graph()->axes())->at(1);
            tr[ *plot->lineColor()] = (unsigned int)tr[ *na__->graph()->titleColor()];
            tr[ *plot->intensity()] = 2.0;
            return true;
        });
        XScopedLock<XMutex> lock(m_lcrPlotMutex);
        m_lcrPlot = plot;
    }
}
void XAutoLCTuner::onAbortTuningTouched(const Snapshot &shot, XTouchableNode *) {
    iterate_commit_while([=](Transaction &tr)->bool{
        if( !tr[ *m_tuning])
            return false;
        clearUIAndPlot(tr);
        tr[ *m_tuning] = false;
        tr[ *this].timeSTMChanged = {};
        return true;
    });
}
XString
XAutoLCTuner::updatePresetAngleTable(const XString &table, double freq,
    double stm1, double stm2, bool has_stm2, unsigned int maxrows) {
    struct Row {double f, stms[2];};
    std::deque<Row> rows;
    {
        std::stringstream ss;
        ss << table;
        std::string line;
        while(std::getline(ss, line)) {
            if(line.empty())
                break; //the reader in analyze() stops here too.
            Row r; r.stms[0] = 0.0; r.stms[1] = 0.0;
            int ret = sscanf(line.c_str(), "%lf %lf %lf", &r.f, &r.stms[0], &r.stms[1]);
            if(ret >= 2)
                rows.push_back(r);
        }
    }
    //Drop rows at (nearly) the same frequency as the new one.  Two rows with
    //equal frequencies would make the interpolation in analyze() divide by
    //zero, fall through its bracketing test and use uninitialized angles.
    const double merge = 5e-3; //[MHz]
    for(auto it = rows.begin(); it != rows.end();)
        it = (fabs(it->f - freq) < merge) ? rows.erase(it) : it + 1;

    Row nr; nr.f = freq; nr.stms[0] = stm1; nr.stms[1] = stm2;
    rows.push_back(nr);
    std::sort(rows.begin(), rows.end(),
        [](const Row &a, const Row &b){return a.f < b.f;});

    //Thin out to maxrows.  Repeatedly drop one of the closest neighbouring
    //pair, never the row just recorded: that keeps the spacing as even as the
    //measured frequencies allow, and even spacing is what sets how far outside
    //the table analyze() will still extrapolate (half of the end interval).
    while((maxrows >= 2) && (rows.size() > maxrows)) {
        unsigned int drop = 0;
        double best = -1.0;
        for(unsigned int i = 0; i + 1 < rows.size(); ++i) {
            double gap = rows[i + 1].f - rows[i].f;
            if((best < 0.0) || (gap < best)) {
                //of the too-close pair, discard the one that is not the new row
                unsigned int cand = (fabs(rows[i].f - freq) < merge) ? i + 1 : i;
                best = gap;
                drop = cand;
            }
        }
        rows.erase(rows.begin() + drop);
    }

    XString out;
    for(auto &&r: rows) {
        if(has_stm2)
            out += formatString("%.4f %.3f %.3f\n", r.f, r.stms[0], r.stms[1]);
        else
            out += formatString("%.4f %.3f\n", r.f, r.stms[0]);
    }
    return out;
}
void XAutoLCTuner::onAddPresetAnglesTouched(const Snapshot &shot, XTouchableNode *) {
    // Freq[MHz] STM1[deg] STM2[deg]
    //Where the STMs are, read from them: targetSTMValues follows them only
    //once a trace has been analysed, and before that it is zero.
    Snapshot shot_this( *this);
    const shared_ptr<XMotorDriver> stms[] = {shot_this[ *stm1()], shot_this[ *stm2()]};
    double positions[2] = {0.0, 0.0};
    for(int i: {0, 1})
        if(stms[i])
            positions[i] = Snapshot( *stms[i])[ *stms[i]->position()->value()];
    iterate_commit([=](Transaction &tr){
        XString str = tr[ *m_descPresetAngles].to_str() + formatString(" %.4f", (double)tr[ *target()]);
        if(stms[0])
            str += formatString(" %.3f", positions[0]);
        if(stms[1])
            str += formatString(" %.3f", positions[1]);
        tr[ *m_descPresetAngles] = str + "\n";
    });
}

void
XAutoLCTuner::rollBack(Transaction &tr, XString &&message) {
//    if(20.0 * log10(tr[ *this].smallestRLAtF0) < -3.0) {
//        abortTuningFromAnalyze(tr, 0.0, std::move(message));
//    }
    if(tr[ *this].iterationCount > 6) {
        //Iteration count exceeds a limit.
        abortTuningFromAnalyze(tr, 1.0, std::move(message));
    }
    //rolls back to good positions.
    tr[ *this].timeSTMChanged = XTime::now();
    tr[ *this].targetSTMValues = tr[ *this].bestSTMValues;
    tr[ *this].smallestRLAtF0 = 1; //resets the memory.
    tr[ *this].smallestRLMin = 1;
    tr[ *this].resetToFirstStage();
    tr[ *this].sor = std::max(0.1, tr[ *this].sor * 0.7);
    tr[ *m_status] = message + formatString("Rolls back, SOR=%.2f.", (double)tr[ *this].sor);
    throw XSkippedRecordError(__FILE__, __LINE__);
}
void
XAutoLCTuner::clearUIAndPlot(Transaction &tr) {
    tr[ *m_useSTM1].setUIEnabled(true);
    tr[ *m_useSTM2].setUIEnabled(true);
    tr[ *stm1()].setUIEnabled(true);
    tr[ *stm2()].setUIEnabled(true);
    tr[ *m_searchMode].setUIEnabled(true);
    tr[ *abortTuning()].setUIEnabled(false);

    const shared_ptr<XNetworkAnalyzer> na__ = tr[ *netana()];
    //Taken under the lock: the analysis thread reads it, and a closure run
    //again finds nothing left to release.
    shared_ptr<XLCRPlot> plot;
    {
        XScopedLock<XMutex> lock(m_lcrPlotMutex);
        plot.swap(m_lcrPlot);
    }
    if(na__ && plot) {
        try {
            na__->graph()->plots()->release(plot);
        }
        catch (NodeNotFoundError &) {
        }
    }
}
//Bit 0 of an STM's AUX output, as it always was, or channel 1 of a relay
//driver.  Either is written by an immediate listener (XMotorDriver's AUX,
//XRelayDriver::onOutputChanged), so the hardware has been told by the time
//the commit returns; what relaySettleTime() waits for is the relays' throw.
void
XAutoLCTuner::routeRFRelays(const Snapshot &shot_this, bool to_vna) {
    if(shared_ptr<XMotorDriver> stm = shot_this[ *relayDriver()]) {
        stm->iterate_commit([=](Transaction &tr){
            tr[ *stm->auxBits()] = to_vna ? 0x1u : 0x0u;
        });
    }
    else if(shared_ptr<XRelayDriver> relay = shot_this[ *relayDriver()]) {
        if(relay->numChannels())
            relay->iterate_commit([=](Transaction &tr){
                tr[ *relay->channelOutput(0)] = to_vna;
            });
    }
}
void
XAutoLCTuner::scanContinue(Transaction &tr, const Snapshot &shot_this,
    const Snapshot &shot_others, const Snapshot &shot_na, double f0) {
    int axis = shot_this[ *this].scanAxis;
    shared_ptr<XMotorDriver> stm = axis ? shot_this[ *stm2()] : shot_this[ *stm1()];
    const shared_ptr<XNetworkAnalyzer> na__ = shot_this[ *netana()];
    if( !stm || !na__) {
        tr[ *this].scanAxis = -1;
        tr[ *this].scanPoints.reset();
        throw XSkippedRecordError(__FILE__, __LINE__);
    }
    //The move was commanded once, when the scan began; nothing is to re-issue
    //it while the run is in progress.  visualize() acts on this being set.
    if(shot_this[ *this].timeSTMChanged.isSet())
        tr[ *this].timeSTMChanged = {};

    //|S11| straight off the trace at f0.  No LCR fit here: fitting is what the
    //stepwise search does between motions, and the point of a scan is that the
    //motion never stops.
    int trace_len = shot_na[ *na__].length();
    double trace_dfreq = shot_na[ *na__].freqInterval();
    double trace_start = shot_na[ *na__].startFreq();
    long idx = lrint((f0 - trace_start) / trace_dfreq);
    if((trace_len < 1) || (idx < 0) || (idx >= trace_len)) {
        tr[ *this].scanAxis = -1;
        tr[ *this].scanPoints.reset();
        tr[ *m_status] = "Scan: f0 is outside the sweep.";
        throw XSkippedRecordError(__FILE__, __LINE__);
    }
    double rl = std::abs(shot_na[ *na__].trace()[idx]);
    double angle = shot_others[ *stm->position()->value()];

    auto points = std::make_shared<std::vector<std::pair<double, double>>>();
    if(shot_this[ *this].scanPoints)
        *points = *shot_this[ *this].scanPoints;
    points->emplace_back(angle, rl);
    tr[ *this].scanPoints = points;

    bool running = !shot_others[ *stm->ready()];
    if(running && (points->size() < 200)) {
        tr[ *m_status] = formatString("Scanning STM%d: %.1f deg., %.2f dB (%u frames).",
            axis + 1, angle, 20.0 * log10(std::max(rl, 1e-10)), (unsigned)points->size());
        throw XSkippedRecordError(__FILE__, __LINE__);
    }

    //The run is over.  Whether it is usable is decided from the run itself,
    //with no constant that would have to be measured per rig (user): the
    //frames have to be enough to show a shape, and the angle each frame can be
    //blamed for -- the gap to its neighbour, which is the position readout's
    //rate against the sweep rate -- has to be small against the whole span.
    tr[ *this].scanAxis = -1;
    tr[ *this].scanPoints.reset();
    auto &pts = *points;
    double span = fabs(pts.back().first - pts.front().first);
    double gapmax = 0.0;
    for(size_t i = 1; i < pts.size(); ++i)
        gapmax = std::max(gapmax, fabs(pts[i].first - pts[i - 1].first));
    size_t imin = 0;
    for(size_t i = 1; i < pts.size(); ++i)
        if(pts[i].second < pts[imin].second) imin = i;
    XString message = formatString("Scan STM%d: %u frames over %.1f deg., largest gap %.1f deg.\n",
        axis + 1, (unsigned)pts.size(), span, gapmax);
    if((pts.size() < 5) || (span < 4 * gapmax)) {
        //Not this rig, or not this speed.  Nothing is adopted and the stepwise
        //search simply carries on -- which is why this can be tried at all.
        tr[ *m_status] = message + "Not usable; back to stepwise.";
        throw XSkippedRecordError(__FILE__, __LINE__);
    }
    if((imin == 0) || (imin + 1 == pts.size())) {
        tr[ *m_status] = message + "Minimum not bracketed; back to stepwise.";
        throw XSkippedRecordError(__FILE__, __LINE__);
    }
    //Parabola through the three points around the smallest one.
    double x0 = pts[imin - 1].first, x1 = pts[imin].first, x2 = pts[imin + 1].first;
    double y0 = pts[imin - 1].second, y1 = pts[imin].second, y2 = pts[imin + 1].second;
    double d1 = (y2 - y1) / (x2 - x1), d0 = (y1 - y0) / (x1 - x0);
    double best = x1;
    if(fabs(d1 - d0) > 1e-12)
        best = 0.5 * ((x1 + x2) - d1 * (x2 - x0) / (d1 - d0));
    //Only inside the bracket: an extrapolated vertex is the fit failing, not
    //an angle to drive to.
    if((best < std::min(x0, x2)) || (best > std::max(x0, x2)))
        best = x1;
    tr[ *this].targetSTMValues[axis] = best;
    tr[ *this].timeSTMChanged = XTime::now();
    tr[ *this].resetToFirstStage();
    tr[ *this].noImprovement = 0;
    tr[ *m_status] = message + formatString("Minimum %.2f dB at %.1f deg.",
        20.0 * log10(std::max(pts[imin].second, 1e-10)), best);
    throw XSkippedRecordError(__FILE__, __LINE__);
}
void
XAutoLCTuner::watchMove(Transaction &tr, const Snapshot &shot_na) {
    const Snapshot &shot_this(tr);
    if( !shot_this[ *tuning()]) {
        //Aborted: the STMs finish the step, as they did before there was a
        //watch, and the tune no longer decides anything about them.
        tr[ *this].moveWatch.armed = false;
        return;
    }
    if(shot_this[ *this].moveWatch.stopped) {
        tr[ *this].stopSTMs = true; //until they have; a stop that did not reach them is sent again.
        return;
    }
    const shared_ptr<XNetworkAnalyzer> na__ = shot_this[ *netana()];
    if( !na__)
        return;
    double f0 = shot_this[ *target()];
    int len = shot_na[ *na__].length();
    //trace() is at(0) of the points: there must be some.  A reading of none
    //is no dip, which counts the angle turned as blind.
    lctuner::TraceReading reading;
    if(len >= 5)
        reading = lctuner::readTrace(shot_na[ *na__].trace(), len,
            shot_na[ *na__].startFreq(), shot_na[ *na__].freqInterval(), f0);
    auto watch = shot_this[ *this].moveWatch;
    auto verdict = watch.update(reading, f0, shot_this[ *this].positionsSeen);
    tr[ *this].moveWatch = watch;
    if(verdict == lctuner::MoveWatch::Verdict::Go)
        return;
    tr[ *this].stopSTMs = true;
    XString seen;
    if(reading.dip)
        seen += formatString("dip at %.4f MHz, ", reading.dipFreq);
    if(std::isfinite(reading.rlAtF0))
        seen += formatString("%.2f dB at f0, ", 20.0 * log10(std::max(reading.rlAtF0, 1e-10)));
    tr[ *m_status] = formatString("Stopping the step, %s: %sSTM1 %.1f, STM2 %.1f deg.",
        lctuner::MoveWatch::describe(verdict), seen.c_str(),
        shot_this[ *this].positionsSeen[0], shot_this[ *this].positionsSeen[1]);
}
//Alternate and Servo: the searches that see through backlash, in
//lctunersearch.h.  The search is a pure function of what it has seen, so the
//Payload keeps only that log, and every sweep replays it (lctuner::next()).
void
XAutoLCTuner::searchStep(Transaction &tr, const shared_ptr<LCRFit> &fit, bool reliable,
    double f0, double rl_at_f0, XString &&message) {
    const Snapshot &shot_this(tr);
    bool servo = ((int)shot_this[ *searchMode()] == 2);
    //A search takes a fit for the capacitors' positions; a poor one would
    //mislead it for the rest of the tune.  The timeout bounds the waiting.
    if( !reliable || !(fit->c1err() > 0.0) || !(fit->c2err() > 0.0)) {
        tr[ *m_status] = message + "Waiting for a fit to steer by.";
        throw XSkippedRecordError(__FILE__, __LINE__);
    }
    tr[ *this].fitLast = fit;
    auto log = std::make_shared<lctuner::Log>();
    if(shot_this[ *this].searchLog)
        *log = *shot_this[ *this].searchLog;
    lctuner::Step step = lctuner::next(servo ? lctuner::Search::Servo : lctuner::Search::Alternate,
        f0 * 1e6, *log, fit->circuit());
    tr[ *this].searchLog = log;
    switch(step.kind) {
    case lctuner::Step::Kind::Measure:
        tr[ *m_status] = message + "Another sweep at this position.";
        throw XSkippedRecordError(__FILE__, __LINE__);
    case lctuner::Step::Kind::GiveUp:
        message += "The search has no way left to try.";
        abortTuningFromAnalyze(tr, rl_at_f0, std::move(message));
    case lctuner::Step::Kind::Move:
        break;
    }
    for(int i: {0, 1})
        tr[ *this].targetSTMValues[i] += step.d[i];
    tr[ *this].searchMoved = true;
    tr[ *this].timeSTMChanged = XTime::now();
    tr[ *m_status] = message + formatString("%s: STM1 %+.2f deg., STM2 %+.2f deg.",
        servo ? "Servo" : "Alternate", step.d[0], step.d[1]);
    throw XSkippedRecordError(__FILE__, __LINE__);
}
void
XAutoLCTuner::abortTuningFromAnalyze(Transaction &tr, double rl_at_f0, XString &&message) {
    message += "\n";
    double tune_approach_goal2 = pow(10.0, 0.05 * tr[ *reflectionRequired()]);
    if((tune_approach_goal2 > tr[ *this].smallestRLAtF0) && !tr[ *this].isTargetAbondoned) {
        message += "Softens target value.\n";
        tr[ *this].resetToFirstStage();
        tr[ *this].smallestRLAtF0 = 1.0;
        tr[ *this].smallestRLMin = 1.0;
        tr[ *this].iterationCount = 0;
        tr[ *this].timeSTMChanged = XTime::now();
        tr[ *this].started = XTime::now();
        tr[ *this].isTargetAbondoned = true;
        rollBack(tr, std::move(message)); //rolls back and skps.
    }
    clearUIAndPlot(tr);
    tr[ *m_tuning] = false;
    tr[ *m_status] = message + "Abort.";
    if(rl_at_f0 > tr[ *this].smallestRLAtF0) {
        tr[ *this].timeSTMChanged = XTime::now();
        tr[ *this].targetSTMValues = tr[ *this].bestSTMValues;
        throw XRecordError(i18n("Aborting. Out of tune, or capacitors have sticked. Back to better positions."), __FILE__, __LINE__);
    }
    throw XRecordError(i18n("Aborting. Out of tune, or capacitors have sticked."), __FILE__, __LINE__);
}

bool XAutoLCTuner::checkDependency(const Snapshot &shot_this,
    const Snapshot &shot_emitter, const Snapshot &shot_others,
    XDriver *emitter) const {
    const shared_ptr<XMotorDriver> stm1__ = shot_this[ *stm1()];
    const shared_ptr<XMotorDriver> stm2__ = shot_this[ *stm2()];
    const shared_ptr<XNetworkAnalyzer> na__ = shot_this[ *netana()];
    if( !na__)
        return false;
    if(stm1__ == stm2__)
        return false;
    if(emitter != na__.get())
        return false;
    return true;
}
void
XAutoLCTuner::analyze(Transaction &tr, const Snapshot &shot_emitter,
    const Snapshot &shot_others,
    XDriver *emitter) {
    const Snapshot &shot_this(tr);
    const Snapshot &shot_na(shot_emitter);

    shared_ptr<XMotorDriver> stm1__ = shot_this[ *stm1()];
    shared_ptr<XMotorDriver> stm2__ = shot_this[ *stm2()];

    //A scan keeps what every other stage throws away: the traces taken WHILE
    //an axis is turning are the trajectory it reads the minimum off.  The
    //target is left alone too, since it is the far end of the run and the
    //motor is on its way there.
    bool scanning = (shot_this[ *this].scanAxis >= 0);

    //remembers original position.
    for(int i: {0, 1}) {
        if(shared_ptr<XMotorDriver> stm = i ? stm2__ : stm1__) {
            double pos = shot_others[ *stm->position()->value()];
            tr[ *this].positionsSeen[i] = pos;
            if( !scanning)
                tr[ *this].targetSTMValues[i] = pos;
        }
    }
    tr[ *this].searchMoved = false;
    tr[ *this].stopSTMs = false;

    if( !shot_this[ *useSTM1()]) stm1__.reset();
    if( !shot_this[ *useSTM2()]) stm2__.reset();
    //Alternate and Servo (lctunersearch.h) steer both STMs; with one STM the
    //Newton search's single-axis branch is the same thing.
    bool searching = ((int)shot_this[ *searchMode()] != 0) && stm1__ && stm2__;
    if( !scanning && ((stm1__ && !shot_others[ *stm1__->ready()]) ||
            ( stm2__  && !shot_others[ *stm2__->ready()]))) {
        tr[ *this].timeSTMChanged = XTime::now();
        //Skipped for the tune, but read for whether to stop a Newton step.
        if(shot_this[ *this].moveWatch.armed)
            watchMove(tr, shot_na);
        throw XSkippedRecordError(__FILE__, __LINE__); //STM is moving. skip.
    }

    if( !scanning && shot_this[ *this].timeSTMChanged.isSet()) {
        if((stm1__ && (shot_others[ *stm1__].timeAwared() < shot_this[ *this].timeSTMChanged)) ||
            (stm2__ && (shot_others[ *stm2__].timeAwared() < shot_this[ *this].timeSTMChanged))) {
            throw XSkippedRecordError(__FILE__, __LINE__); //STM ready status is too old. Useless.
        }
        tr[ *this].timeSTMChanged = {}; //valid ready state are confirmed.
        tr[ *this].moveWatch.armed = false; //at rest: the step is over, cut short or not.
        tr[ *this].taintedCount = 1; //# of incoming traces to be skipped.
//        if((stm1__ && (shot_this[ *this].timeAwared() - shot_others[ *stm1__].time() < 0)) ||
//            (stm2__ && (shot_this[ *this].timeAwared() - shot_others[ *stm2__].time() < 0)))
//            throw XSkippedRecordError(__FILE__, __LINE__); //the present data may involve one during STM movement. reload.
    }
    if( !scanning && shot_this[ *this].taintedCount) {
        tr[ *this].taintedCount--;
        throw XSkippedRecordError(__FILE__, __LINE__); //the present data might be unreliable due to STM movement. reload.
    }
    if( !shot_this[ *tuning()]) {
        throw XSkippedRecordError(__FILE__, __LINE__);
    }
    if( !stm1__ && !stm2__) {
        tr[ *m_tuning] = false;
        throw XSkippedRecordError(__FILE__, __LINE__);
    }

    XString message;
    double f0 = shot_this[ *target()];

    if(scanning) {
        scanContinue(tr, shot_this, shot_others, shot_na, f0); //always throws
        return;
    }

    double trust_preset_angles = shot_this[trustPresetAnglesInPercent()] * 0.01;
    //Preset angles: before every Newton iteration, but before a search only
    //once, as a move of its own -- a search must take its first fit where it
    //starts, and an empty searchLog says it has.  Not iterationCount, which
    //every bit of progress zeroes: a search then went back to the presets
    //after each step that helped.  Fully trusted, the presets are taken and
    //success declared whatever the search.
    bool presets_due = searching ?
        ( !shot_this[ *this].searchLog || (trust_preset_angles > 0.99)) :
        !shot_this[ *this].fitOrig;
    if(presets_due) {
        bool preset_jump = false;
        if(trust_preset_angles > 0.1e-2) {
            //reads preset values for STMs
            struct PresetAngles {
                double stms[2];
                double targetFreq;
                bool operator<(const PresetAngles &x) const {return targetFreq < x.targetFreq;}
            };
            std::deque<PresetAngles> presetAngles;
            std::stringstream ss;
            ss << shot_this[ *descPresetAngles()].to_str();
            std::string line;
            while(std::getline(ss, line)) {
                if(line.empty()) break;
                PresetAngles p;
                int ret = sscanf(line.c_str(), "%lf %lf %lf", &p.targetFreq, &p.stms[0], &p.stms[1]);
                if((stm1__ && stm2__ && (ret < 3)) || (ret < 2)) {
                    message += "Bad format in description of preset angles...";
                    throw XSkippedRecordError(__FILE__, __LINE__);
                }
                presetAngles.push_back(p);
            }
            if(presetAngles.size()) {
                std::sort(presetAngles.begin(), presetAngles.end());
                //`stms` used to be read even when no interval matched, i.e.
                //uninitialised stack driven into the capacitor targets.  Three
                //ways to reach that: a single-row table (the loop below never
                //runs), a frequency outside the table and outside the +-half
                //interval extrapolation window, and duplicate frequencies
                //making `a` inf/nan so every test is false.  Whatever happened
                //to be on the stack was then blended in with weight
                //trust_preset_angles and the motors were told to go there.
                double stms[2] = {0.0, 0.0};
                bool bracketed = false;
                for(unsigned int i = 1; i < presetAngles.size(); ++i) {
                    double df = presetAngles[i].targetFreq - presetAngles[i - 1].targetFreq;
                    if(df == 0.0)
                        continue; //duplicate frequencies: no interval to interpolate over.
                    double a = (f0 - presetAngles[i - 1].targetFreq) / df;
                    if(((0 <= a) && (a <= 1)) ||
                            ((i == 1) && (a < 0) && (a > -0.5)) ||
                            ((i == presetAngles.size() - 1) && (a > 1) && (a < 1.5))) {
                        //bilinear interpolation/extrapolation
                        for(int j: {0,1})
                            stms[j] = presetAngles[i - 1].stms[j] * (1 - a) + presetAngles[i].stms[j] * a;
                        bracketed = true;
                    }
                }
                if(bracketed) {
                    message += "Using preset angles.\n";
                    //modifies the original positions before an iteration.
                    for(int j: {0,1}) {
                        tr[ *this].targetSTMValues[j] = shot_this[ *this].targetSTMValues[j] * (1 - trust_preset_angles) + stms[j] * trust_preset_angles;
                    }
                    tr[ *this].timeSTMChanged = XTime::now();
                    preset_jump = true;
                }
                else {
                    //Leave the targets alone rather than move towards a number
                    //nothing computed.  Tuning then proceeds on its own search.
                    message += "Preset angles do not cover this frequency.\n";
                }
            }
        }
        if(shot_this[ *this].timeSTMChanged.isSet() && (trust_preset_angles > 0.99)) {
            //ignores results and goes anyway
            tr[ *m_status] = message + "Fully trusting preset angles.";
            if(tr[ *this].iterationCount) {
                tr[ *succeeded()] = true;
                return;
            }
            //needs to rotate motors.
            tr[ *this].iterationCount++;
            throw XSkippedRecordError(__FILE__, __LINE__);
        }
        if(searching && preset_jump) {
            tr[ *this].searchLog = std::make_shared<const lctuner::Log>();
            tr[ *m_status] = message + "Moving to the preset angles.";
            throw XSkippedRecordError(__FILE__, __LINE__);
        }
    }

    const shared_ptr<XNetworkAnalyzer> na__ = shot_this[ *netana()];

    int trace_len = shot_na[ *na__].length();
    double trace_dfreq = shot_na[ *na__].freqInterval();
    double trace_start = shot_na[ *na__].startFreq();
    double fmin = 0.0, fmin_err;
    double rlmin = 1e10;
    double rl_at_f0 = 0.0;
    double rl_at_f0_sigma;
    double rlmin_sigma = -1.0; //< 0: no fitted dip to judge progress by.
    shared_ptr<LCRFit> lcrfit;
    //analyzes trace.
    {
        const std::complex<double> *trace = &shot_na[ *na__].trace()[0];
        double rl_eval_min = 1e10;
        double zabs_av = 0;
        //searches for minimum in reflection around f0.
        for(int i = 0; i < trace_len; ++i) {
            double z = std::abs(trace[i]);
            zabs_av += z;
            double f = trace_start + i * trace_dfreq;
            double y = 1.0 - ((1.0 - z) * exp( -std::norm((f0 - f) / f0) / (2.0 * 1.0 * 1.0)));
            if(y < rl_eval_min) {
                rl_eval_min = y;
                rlmin = z;
                fmin = f;
            }
        }
        zabs_av /= trace_len;
        //Residue of 1/RL around the origin, approx. 1.0 if the coupling is tight.
        std::complex<double> res_rl_inv = 0.0, z0 = 0.0, z1 = 1.0;
        //searches for minimum in reflection around f0.
        for(int i = 0; i < trace_len; ++i) {
            double z = std::abs(trace[i]);
            double f = trace_start + i * trace_dfreq;
//            double y = 1.0 - ((1.0 - z) * exp( -std::norm((fmin - f) / fmin) / (2.0 * 4.0 * 4.0)));
//            if((y < (rlmin + zabs_av) / 2) &&
            if((z < (rlmin + zabs_av) / 2) &&
                (fabs(f - fmin) < fmin * 0.1)) { //restricts area not to count cables' effect or other resonances.
//                auto z2 = trace[i] * y / z;
                auto z2 = trace[i];
                if(z0 == 0.0)
                     z0 = z2; //the first point under consideration
                else
                    res_rl_inv += std::log(z2 / z1); //line integration for holomorphic.
                z1 = z2;
            }
        }
        res_rl_inv += std::log(z0 / z1);
        res_rl_inv /= std::complex<double>(0.0, 2.0 * M_PI);
        //compensates miscounting.
        if(fabs(res_rl_inv.real()) > 1.5)
            tr[ *this].residue_offset = lrint( -res_rl_inv.real());

        message +=
            formatString("Before Fit: fmin=%.4f MHz, RL=%.2f dB, Res(1/RL)=%.1f%+.1fi(%+d)\n",
                fmin, 20.0 * log10(rlmin),
                res_rl_inv.real(), res_rl_inv.imag(), shot_this[ *this].residue_offset);
        bool is_tight_cpl = (fabs(res_rl_inv.real() + shot_this[ *this].residue_offset) > 0.5);

        //Fits to LCR circuit.  A search's fits go on from the last one, which
        //keeps L1 and so the C1s comparable across the whole tune.
        shared_ptr<const LCRFit> fit_prev = shot_this[ *this].fitOrig;
        if( !fit_prev && searching)
            fit_prev = shot_this[ *this].fitLast;
        if(fit_prev)
            lcrfit = std::make_shared<LCRFit>( *fit_prev);
        else
            lcrfit = std::make_shared<LCRFit>(fmin * 1e6, rlmin, is_tight_cpl);
        lcrfit->setTunedCaps(fmin * 1e6, rlmin, is_tight_cpl);
        auto fitfunc = (LCRFit::TrustFunc)((int)shot_this[ *fitFunc()] % 2);
        bool fit_w_phase = ((int)shot_this[ *fitFunc()] / 2 == 1);
        lcrfit->fit(trace, trace_len, trace_start * 1e6, trace_dfreq * 1e6, fitfunc, fit_w_phase, !fit_prev);
        double fmin_fit = lcrfit->f0() * 1e-6;
        double fmin_fit_err = lcrfit->f0err() * 1e-6;
        double rlmin_fit = std::abs(lcrfit->rl(2.0 * M_PI * lcrfit->f0()));
        rl_at_f0 = std::abs(lcrfit->rl(2.0 * M_PI * f0 * 1e6));
        rl_at_f0_sigma = lcrfit->rlerr(2.0 * M_PI * f0 * 1e6);
        message +=
            formatString("Fit: fres=%.4f+-%.4f MHz, RL=%.2f dB, Q=%.2g, %s",
                fmin_fit, fmin_fit_err,
                log10(rlmin_fit) * 20.0, lcrfit->qValue(), lcrfit->isCouplingTight() ? "Tight" : "Loose");
        if(lcrfit->txLen() > 0.001)
            message += formatString(", %.2f m", lcrfit->txLen());
        message +=
            formatString(", C1=%.2f+-%.2f pF, C2=%.2f+-%.2f pF\n",
                         lcrfit->c1() * 1e12, lcrfit->c1err() * 1e12, lcrfit->c2() * 1e12, lcrfit->c2err() * 1e12);
        tr[ *m_l1].str(formatString("L1=%.2f nH", lcrfit->l1() * 1e9));
        tr[ *m_r1].str(formatString("R1=%.2f Ohm", lcrfit->r1()));
        tr[ *m_r2].str(formatString("R2=%.2f Ohm", lcrfit->r2()));
        tr[ *m_c1].str(formatString("C1=%.2f\n  +-%.2f pF", lcrfit->c1() * 1e12, lcrfit->c1err() * 1e12));
        tr[ *m_c2].str(formatString("C2=%.2f\n  +-%.2f pF", lcrfit->c2() * 1e12, lcrfit->c2err() * 1e12));
//        auto newcaps = lcrfit->tuneCaps(f0 * 1e6);
//        message +=
//            formatString("Fit suggests: C1=%.2f pF, C2=%.2f pF\n", newcaps.first * 1e12, newcaps.second * 1e12);
        if(auto plot = lcrPlot())
            plot->setLCR(lcrfit);

        if((lcrfit->residualError() > 0.1) || std::isnan(fmin_fit_err) ||
            ((fabs(fmin - fmin_fit) > (10 * fmin_fit_err + 6 * trace_dfreq)) && (rlmin < 0.1)) ||
            (fabs(rlmin - rlmin_fit) > 0.2)) {
            message += formatString("Fitting is not reliable, because searched minimum was (%.2f MHz, %.2f dB).\n",
                fmin, 20.0 * log10(rlmin));
            if(shot_this[ *this].fitOrig)
                rollBack(tr, std::move(message));
            message += "Continues anyway.";
            fmin_err = fabs(fmin - fmin_fit);
            //Nor is its reflection at f0, which decides success below and which
            //angles are kept as the best: measure it instead.  (Only a deeper
            //dip already waited for a reliable fit.)
            long idx = lrint((f0 - trace_start) / trace_dfreq);
            if((idx >= 0) && (idx < trace_len)) {
                rl_at_f0 = std::abs(trace[idx]);
                rl_at_f0_sigma = 0.0;
            }
        }
        else {
            fmin = fmin_fit;
            fmin_err = fmin_fit_err;
            rlmin = rlmin_fit;
            rlmin_sigma = lcrfit->rlminerr();
        }
    }

    double tune_approach_goal = pow(10.0, 0.05 * shot_this[ *reflectionTargeted()]);
    if(shot_this[ *this].isTargetAbondoned)
        tune_approach_goal = pow(10.0, 0.05 * shot_this[ *reflectionRequired()]);
    if(rl_at_f0 + rl_at_f0_sigma < tune_approach_goal) {
        tr[ *m_status] = message + "Tuning done satisfactorily.";
        tr[ *succeeded()] = true;
        return;
    }

    //Progress is the reflection at f0 OR the depth of the dip getting better.
    //|RL| at f0 alone counted a deeper dip that landed a little off f0 as a step
    //backwards (user): for a resonance of Q, a detuning of only f0/(10Q) leaves
    //|RL| at f0 near -20 dB however deep the dip, and the frequency is exactly
    //what each step lands least accurately.  Rolling back from there threw the
    //better match away and shrank SOR for nothing.  Only while the dip has not
    //yet reached the targeted reflection, though (user): below it the match is
    //good enough and only the frequency is left, so deepening further off f0 is
    //no progress.  A step that crosses the target still counts.  Where a
    //rollback returns TO is unchanged: bestSTMValues stays the best at f0,
    //which is what the tune is finally judged by.
    bool better_at_f0 = (shot_this[ *this].smallestRLAtF0 > rl_at_f0 + rl_at_f0_sigma);
    bool deeper_dip = (rlmin_sigma >= 0.0) && (shot_this[ *this].smallestRLMin > tune_approach_goal)
        && (shot_this[ *this].smallestRLMin > rlmin + rlmin_sigma);
    if(better_at_f0) {
        //remembers good positions.
        tr[ *this].bestSTMValues = tr[ *this].targetSTMValues;
        tr[ *this].smallestRLAtF0 = rl_at_f0 + rl_at_f0_sigma;
    }
    if(deeper_dip) {
        tr[ *this].smallestRLMin = rlmin + rlmin_sigma;
        if( !better_at_f0)
            message += formatString("Dip deepened to %.2f dB off f0: progress, though not the best at f0.\n",
                20.0 * log10(rlmin));
    }
    if(better_at_f0 || deeper_dip) {
        tr[ *this].iterationCount = 0;
        tr[ *this].noImprovement = 0;
    }
    else
        tr[ *this].noImprovement++;

    bool timeout = (XTime::now() - shot_this[ *this].started > shot_this[ *timeMax()]);
    if(timeout) {
        message += "Time out.";
        abortTuningFromAnalyze(tr, rl_at_f0, std::move(message));//Aborts.
        return;
    }

    if(searching)
        searchStep(tr, lcrfit, rlmin_sigma >= 0.0, f0, rl_at_f0, std::move(message)); //always throws

    int target_stm = ((shot_this[ *this].deltaC1perDeltaSTM[0] == 0.0) && stm1__) ? 0 : 1;

    if( !shot_this[ *this].fitOrig) {
    //The stage just before +Delta rotation.
        //Hand over to a scan, if the search has learned what a scan needs and
        //has stopped getting anywhere with it (user).  This order matters: the
        //stepwise phase is what supplies the axis, the direction and how far
        //the trajectory can be trusted -- a scan started cold would have to
        //guess all three.  Off unless asked for.
        if(shot_this[ *scanAssist()] && (shot_this[ *this].noImprovement >= 3)) {
            int axis = ((shot_this[ *this].deltaC1perDeltaSTM[0] != 0.0) && stm1__) ? 0 : 1;
            shared_ptr<XMotorDriver> stm = axis ? stm2__ : stm1__;
            if(stm && (shot_this[ *this].deltaC1perDeltaSTM[axis] != 0.0)
                && (shot_this[ *this].stmTrustArea[axis] > 0.0)) {
                //As far as the derivative is still believed to hold, in the
                //direction the last step wanted to go.
                int dir = shot_this[ *this].lastDirection(axis);
                double span = std::min(std::max(shot_this[ *this].stmTrustArea[axis], 60.0), 360.0);
                tr[ *this].scanAxis = axis;
                tr[ *this].scanDir = dir;
                tr[ *this].scanSpan = span;
                tr[ *this].scanPoints.reset();
                tr[ *this].targetSTMValues[axis] += dir * span;
                tr[ *this].timeSTMChanged = XTime::now();
                tr[ *m_status] = message + formatString(
                    "Stuck for %d analyses; scanning STM%d through %.0f deg.",
                    shot_this[ *this].noImprovement, axis + 1, span);
                throw XSkippedRecordError(__FILE__, __LINE__);
            }
        }
        tr[ *this].iterationCount++;
        message += formatString("Iteration %d after the best fit so far.\n", tr[ *this].iterationCount);
        if((shot_this[ *this].iterationCount > shot_this[ *origBackMax()]) && (rl_at_f0 - rl_at_f0_sigma > shot_this[ *this].smallestRLAtF0)) {
            message += formatString("The last %d iterations made situation worse.\n", shot_this[ *this].iterationCount - 1);
            rollBack(tr, std::move(message));
        }
        tr[ *this].fitOrig = lcrfit;
        //follows the last rotation direction.
        tr[ *this].stmDelta[target_stm] =
                Payload::TestDeltaFirst * shot_this[ *this].lastDirection(target_stm);
        tr[ *this].targetSTMValues[target_stm] += shot_this[ *this].stmDelta[target_stm];
        tr[ *this].timeSTMChanged = XTime::now();
        tr[ *m_status] = message + formatString("STM%d: Testing +Delta.", target_stm + 1);;
        throw XSkippedRecordError(__FILE__, __LINE__);
    }
    else {
        double testdelta = shot_this[ *this].stmDelta[target_stm];
        if( !shot_this[ *this].fitRotated) {
        //The stage just after +Delta rotation.
            //move leaves lcrfit null — the `if(lcrfit)` below relies on that,
            //exactly as the old swap-with-null did.
            tr[ *this].fitRotated = std::move(lcrfit);
        }
        else {
            //The stage just after -Delta rotation.
            testdelta *= -1; //polarity for +Delta
        }
        //calculates capacitance changes.
        double dc1dtest = (shot_this[ *this].fitRotated->c1() - shot_this[ *this].fitOrig->c1()) / testdelta;
        double dc2dtest = (shot_this[ *this].fitRotated->c2() - shot_this[ *this].fitOrig->c2()) / testdelta;
        //In quadrature, all of it.  The third fit's error used to be added as
        //c1err^2/|testdelta| -- a variance where a standard deviation belongs,
        //which is not only dimensionally wrong but numerically nothing: with
        //c1err of order 0.1 pF that term is ~1e-27 against a ~1e-14 error, so
        //the -Delta measurement's uncertainty was in effect discarded, and
        //sigma_per_change below came out too small to ask for a wider test
        //when a wider test was exactly what was needed.
        double dc1var = pow(shot_this[ *this].fitRotated->c1err(), 2.0)
                + pow(shot_this[ *this].fitOrig->c1err(), 2.0);
        double dc2var = pow(shot_this[ *this].fitRotated->c2err(), 2.0)
                + pow(shot_this[ *this].fitOrig->c2err(), 2.0);
        if(lcrfit) {
            dc1var += pow(lcrfit->c1err(), 2.0);
            dc2var += pow(lcrfit->c2err(), 2.0);
        }
        double dc1dtest_err = sqrt(dc1var) / fabs(testdelta);
        double dc2dtest_err = sqrt(dc2var) / fabs(testdelta);
        if( !lcrfit) {
            //Nothing has come back from the -Delta rotation yet: no estimate
            //of the backlash, so be pessimistic about the derivative.
            dc1dtest_err *= 2;
            dc2dtest_err *= 2;
        }
        double w1 = dc2dtest_err / fabs(dc2dtest);
        double w2 = dc1dtest_err / fabs(dc1dtest);
        double sigma_per_change = std::min(w1, w2);
        bool further_test = sigma_per_change > 5;
        double backlash = 0.0;
        if(lcrfit) {
            //calculates backlashes.
            double dc1dtest_minus_backlash =
                (lcrfit->c1() - shot_this[ *this].fitRotated->c1()) / (-testdelta);
            double dc2dtest_minus_backlash =
                (lcrfit->c2() - shot_this[ *this].fitRotated->c2()) / (-testdelta);
            double backlash1 = testdelta - dc1dtest_minus_backlash / dc1dtest * testdelta;
            double backlash2 = testdelta - dc2dtest_minus_backlash / dc2dtest * testdelta;
            //A derivative of exactly zero (a capacitor that did not move, or a
            //fit that came back unchanged) leaves its own estimate undefined
            //and its weight infinite: the other one alone, not the Inf/Inf this
            //was, whose NaN went on into stmTrustArea.
            if(dc1dtest == 0.0)
                backlash = backlash2;
            else if(dc2dtest == 0.0)
                backlash = backlash1;
            else {
                backlash = w1 * w1 * backlash1 + w2 * w2 * backlash2;
                backlash /= w1 * w1 + w2 * w2;
            }
            message +=
                formatString("STM%d: dC1/dx = %.2g+-%.2g pF/deg., dC2/dx = %.2g+-%.2g pF/deg., backlash = %.1f deg.\n",
                    target_stm + 1, dc1dtest * 1e12, dc1dtest_err * 1e12, dc2dtest * 1e12, dc2dtest_err * 1e12, backlash);
            further_test = further_test || !std::isfinite(backlash)
                    || (backlash / fabs(testdelta) < -shot_this[ *backlushMinusTh()])
                    || (fabs(backlash / testdelta) > shot_this[ *backlushPlusTh()]);
        }
        double multiplier_to_reach_f0 = (f0 * 1e6 - shot_this[ *this].fitRotated->f0()) / (shot_this[ *this].fitRotated->f0() - shot_this[ *this].fitOrig->f0());
        double rlmin_prev = std::abs(shot_this[ *this].fitOrig->rl(2.0 * M_PI * shot_this[ *this].fitOrig->f0()));
        constexpr long MULTIPLIER_MAX = 6L;
        const double MULTIPLIER_MIN = (fabs(testdelta) < Payload::TestDeltaFirst * 1.1) ? 0.15 : 0.6;
        bool test_with_good_resonance = (std::max(rlmin, rlmin_prev) < tune_approach_goal) &&
            (fabs(multiplier_to_reach_f0) < MULTIPLIER_MAX) && (fabs(multiplier_to_reach_f0) > MULTIPLIER_MIN) && !lcrfit;
        if(further_test || test_with_good_resonance) {
            if(test_with_good_resonance) {
                //The last two steps satisfied the reflection level, but the resonant frequency needs to be tuned.
                //good fit is expected after next 1-axis step.
                testdelta *= multiplier_to_reach_f0;
                message +=
                     formatString("Adjusting test angle to %.1f, Testing +Delta.", (double)fabs(testdelta));
            }
            else {
                //Capacitance is sticking, test angle is too small, or poor fitting.
                //
                //As large as the backlash makes necessary, and no larger.  The
                //rule was a blind multiplier, min(6, 2 + 5*|backlash/delta|),
                //which is the CAP for anything past |backlash/delta| = 0.8 --
                //so a 10 deg. test became 60, and one noisy backlash estimate
                //took 60 to 360 and 360 to the 720 that aborts the tune.  What
                //the test actually needs is an angle the backlash is small
                //against: aim at half the threshold that asked for a wider
                //test in the first place, i.e. |backlash/delta| = 0.3 at the
                //default.  Never more than the old rule gave (3.33x <= 2+5x
                //for every x >= 0) and never less than doubling, which is what
                //a poor fit with no backlash to speak of still deserves.
                double th = shot_this[ *backlushPlusTh()];
                double wanted = (th > 0.0) ? fabs(backlash) / (0.5 * th) : 0.0;
                double mult = std::min<double>(MULTIPLIER_MAX,
                    std::max<double>(2.0, wanted / fabs(testdelta)));
                testdelta = fabs(testdelta) * mult * shot_this[ *this].lastDirection(target_stm); //follows the last direction to minimize backlash.
                message +=
                     formatString("Increasing test angle x%.1f to %.1f, Testing +Delta.",
                        mult, (double)fabs(testdelta));
            }
           if(fabs(testdelta) > Payload::TestDeltaMax) {
               abortTuningFromAnalyze(tr, rl_at_f0, std::move(message));//C1/C2 is useless. Aborts.
               return;
           }
           //rotates C more and try again.
           if(lcrfit)
                tr[ *this].fitRotated = std::move(lcrfit);
           tr[ *this].fitOrig = std::move(tr[ *this].fitRotated);
           tr[ *this].stmDelta[target_stm] = testdelta;
           tr[ *this].targetSTMValues[target_stm] += shot_this[ *this].stmDelta[target_stm];
           tr[ *this].timeSTMChanged = XTime::now();
           tr[ *m_status] = message;
           throw XSkippedRecordError(__FILE__, __LINE__);
        }
        if( !lcrfit) {
            tr[ *this].stmDelta[target_stm] *= -1.0; //opposite direction.
            tr[ *this].targetSTMValues[target_stm] += shot_this[ *this].stmDelta[target_stm];
            tr[ *this].timeSTMChanged = XTime::now();
            tr[ *m_status] = message + formatString("STM%d: Testing -Delta.", target_stm + 1);;
            throw XSkippedRecordError(__FILE__, __LINE__);
        }
        if(backlash < 0) backlash = 0; //unphysical
        tr[ *this].stmBacklash[target_stm] = backlash;
        tr[ *this].stmTrustArea[target_stm] =
            std::min(fabs(testdelta) * std::min(fabs(testdelta) / backlash * 2, 50.0), 10.0 * 360); //Payload::DeltaMax);
        tr[ *this].deltaC1perDeltaSTM[target_stm] = dc1dtest;
        tr[ *this].deltaC2perDeltaSTM[target_stm] = dc2dtest;
        tr[ *this].clearSTMDelta();
        if(stm1__ && stm2__) {
            target_stm = 1 - target_stm; //STM1
            if(tr[ *this].deltaC1perDeltaSTM[target_stm] == 0.0) {
                //go to next test for another STM.
                tr[ *this].fitOrig = lcrfit;
                tr[ *this].fitRotated.reset();
                //follows the last rotation direction.
                tr[ *this].stmDelta[target_stm] =
                        Payload::TestDeltaFirst * shot_this[ *this].lastDirection(target_stm);
                tr[ *this].targetSTMValues[target_stm] += shot_this[ *this].stmDelta[target_stm];
                tr[ *this].timeSTMChanged = XTime::now();
                tr[ *m_status] = message + formatString("STM%d: Testing +Delta", target_stm + 1);
                throw XSkippedRecordError(__FILE__, __LINE__);
            }
        }
    }
    //Final stage.
    std::array<double, 2> drot{{0.0, 0.0}}; //rotations.
    double c1, c2;
    std::tie(c1, c2) = lcrfit->tuneCaps(f0 * 1e6); //suggests capacitances.
    message +=
        formatString("Fit suggests: C1=%.2f pF, C2=%.2f pF\n", c1 * 1e12, c2 * 1e12);
    double dc1 = c1 - lcrfit->c1();
    double dc2 = c2 - lcrfit->c2();
    if(stm1__ && stm2__) {
        double a,b,c,d;
        a = shot_this[ *this].deltaC1perDeltaSTM[0];
        b = shot_this[ *this].deltaC1perDeltaSTM[1];
        c = shot_this[ *this].deltaC2perDeltaSTM[0];
        d = shot_this[ *this].deltaC2perDeltaSTM[1];
        double det = a*d - b*c;
        drot[0] = (d * dc1 - b * dc2) / det;
        drot[1] = (-c * dc1 + a * dc2) / det;
    }
    else {
        double minrl = 1.0;
        double k1 = dc1 / shot_this[ *this].deltaC1perDeltaSTM[target_stm];
        double k2 = dc2 / shot_this[ *this].deltaC2perDeltaSTM[target_stm];
        LCRFit newlcr( *lcrfit);
        c1 = newlcr.c1();
        c2 = newlcr.c2();
        //searches for minimum.
        for(double coeff = -1; coeff < 2; coeff += 0.1) {
            double k = k1 * coeff + k2 * (1.0 - coeff);
            newlcr.setCaps(c1 + k *  shot_this[ *this].deltaC1perDeltaSTM[target_stm],
                    c2 + k * shot_this[ *this].deltaC2perDeltaSTM[target_stm]);
            double rl = std::abs(newlcr.rl(2.0 * M_PI * f0 * 1e6));
            if(minrl > rl) {
                minrl = rl;
                drot[target_stm] = k;
            }
        }
    }
    message += formatString("Suggested pos: %.1f, %.1f; rot.: %.1f, %.1f\n",
        shot_this[ *this].targetSTMValues[0] + drot[0], shot_this[ *this].targetSTMValues[1]  + drot[1],
        drot[0], drot[1]);
    //Subtracts backlashes
    //Comment: this seems to be unnecessary.
    for(int i: {0, 1}) {
        if(shot_this[ *this].lastDirection(i) * drot[i] < 0)
            drot[i] += shot_this[ *backlashRecoveryFactor()] *
                shot_this[ *this].lastDirection(i) * shot_this[ *this].stmBacklash[i];
    }
    //Limits rotations.
    for(int i: {0, 1})
        drot[i] *= shot_this[ *this].sor;
    //Only an axis that turns has a trust area to exceed.  One never tested has
    //none, and its 0/0 made this NaN -- which "rotpertrust > 1.0" below then
    //waved through: with STM2 alone, no step was ever limited.
    double rotpertrust = 0.0;
    for(int i: {0, 1})
        if(drot[i] != 0.0)
            rotpertrust = std::max(rotpertrust, fabs(drot[i]) / shot_this[ *this].stmTrustArea[i]);
    if(shot_this[ *this].smallestRLAtF0 > rl_at_f0 + rl_at_f0_sigma) {
        //Limit with respect to the best fit values.
        for(int i: {0, 1}) {
            double rottobest = shot_this[ *this].bestSTMValues[i] - shot_this[ *this].targetSTMValues[i];
            if(fabs(rottobest) > fabs(shot_this[ *this].stmDelta[i]))
                rotpertrust = std::max(rotpertrust, fabs(drot[i] / rottobest));
        }
    }
    if(rotpertrust > 1.0)
        for(auto &&dx: drot)
            dx /= rotpertrust;
    for(int i: {0, 1}) {
        tr[ *this].stmDelta[i] = drot[i];
        tr[ *this].targetSTMValues[i] += drot[i];
    }
    tr[ *this].resetToFirstStage();
    tr[ *this].timeSTMChanged = XTime::now();
    //The step rests on derivatives a backlash can make several times too
    //small (2026-12-04: 2886 deg. through f0), so the traces taken on the way
    //are watched (watchMove()).  Only this step: a test or a scan has to cover
    //its whole angle to mean anything, and a rollback goes where the tune has
    //already been.  This trace, taken at rest, is where the step starts from.
    tr[ *this].moveWatch.arm(
        lctuner::readTrace(shot_na[ *na__].trace(), trace_len, trace_start, trace_dfreq, f0),
        f0, shot_this[ *this].positionsSeen, Payload::TestDeltaMax,
        {{(bool)stm1__, (bool)stm2__}}); //an STM that is not used has been reset.

    tr[ *m_status] = message;
    throw XSkippedRecordError(__FILE__, __LINE__);
}
void
XAutoLCTuner::visualize(const Snapshot &shot_this) {
    const shared_ptr<XMotorDriver> stm1__ = shot_this[ *stm1()];
    const shared_ptr<XMotorDriver> stm2__ = shot_this[ *stm2()];
    const shared_ptr<XMotorDriver> stms[] = {stm1__, stm2__};
    if(shot_this[ *this].stopSTMs) {
        //The watch over a Newton step says it has gone far enough (watchMove()).
        //A stop also sets the STM's target to where it is, so nothing sends it
        //on; the STMs the tune does not use are left alone.
        const bool used[] = {shot_this[ *useSTM1()], shot_this[ *useSTM2()]};
        for(int i: {0, 1}) {
            auto stm = stms[i];
            if(stm && used[i])
                stm->iterate_commit([=](Transaction &tr){
                    tr[ *stm->stopMotor()].touch();
                });
        }
    }
    //Only after a success.  A failed or aborted tune leaves the RF relays on the
    //VNA path and the STMs energized on purpose: the user then finishes the
    //tuning by hand, and the frequency sweep waits for that.
    //\sa XNMRFSpectrum::onTuningChanged() ("awaiting manual tuning").
    if(shot_this[ *tuning()]) {
        if(shot_this[ *succeeded()]){
            for(auto &&stm: stms) {
                if(stm) {
                    stm->iterate_commit([=](Transaction &tr){
                        tr[ *stm->active()] = false; //Deactivates motor.
                    });
                }
            }
            routeRFRelays(shot_this, false);
            //The relays have been told by now (see routeRFRelays()): this
            //wait is purely for them to physically throw.  A sweep switches
            //the pulser back on the instant tuning() goes false
            //(XNMRFSpectrum::onTuningChanged), so if this is too short the
            //first pulse goes into the still-selected VNA path -- which reads
            //back as a bogus FWD/BWD spike, not as a mismatch.
            {
                int settle_ms = shot_this[ *m_relaySettleTime];
                msecsleep((settle_ms > 0) ? settle_ms : 0);
            }
            iterate_commit([=](Transaction &tr){
                tr[ *tuning()] = false;//finishes tuning successfully.
                //Record the angles that just worked, so a later tune nearby can
                //be fed forward from them instead of hunting.  Done here, in the
                //same commit that ends a SUCCESSFUL tune, because this is the
                //only place where both "it worked" and the final
                //targetSTMValues are known.  A failed or aborted tune must not
                //be recorded: its angles are wherever the search gave up.
                if(tr[ *m_presetAutoSave]) {
                    tr[ *m_descPresetAngles] = updatePresetAngleTable(
                        tr[ *m_descPresetAngles].to_str(),
                        (double)tr[ *target()],
                        tr[ *this].targetSTMValues[0],
                        tr[ *this].targetSTMValues[1],
                        (bool)stm2__, (unsigned int)tr[ *m_presetMaxRows]);
                }
                clearUIAndPlot(tr);
            });
        }
    }
    if(shot_this[ *this].timeSTMChanged.isSet()) {
        //From where analyze() saw the STM (positionsSeen), so nothing goes out
        //that analyze() did not ask for.  A search step goes out by however
        //little: at high Q one can be well under the 0.5 deg. the rest keep to.
        for(int i: {0, 1}) {
            auto stm = stms[i];
            if(stm) {
                double drot = shot_this[ *this].targetSTMValues[i] - shot_this[ *this].positionsSeen[i];
                if(shot_this[ *this].searchMoved ? (drot != 0.0) : (fabs(drot) > 0.5)) {
                    trans( *m_status) =
                            formatString("STM%d += %.1f deg.", i + 1, drot);
                    stm->iterate_commit([=](Transaction &tr){
                        tr[ *stm->target()] = shot_this[ *this].targetSTMValues[i];
                    });
                }
            }
        }
        if( !shot_this[ *tuning()]) {
            trans( *this).timeSTMChanged = {};
        }
    }
}

