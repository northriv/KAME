/***************************************************************************
        Copyright (C) 2002-2026 Kentaro Kitagawa
		                   kitag@issp.u-tokyo.ac.jp

		This program is free software; you can redistribute it and/or
		modify it under the terms of the GNU General Public
		License as published by the Free Software Foundation; either
		version 2 of the License, or (at your option) any later version.

		You should have received a copy of the GNU General
		Public License and a list of authors along with this program;
		see the files COPYING and AUTHORS.
***************************************************************************/
//! The LC auto-tuner's watch over its own Newton steps, kept free of KAME so
//! that a simulator can run the very same code.
//!
//! A Newton step goes out to the STMs in one command, and analyze() used to
//! throw away every trace until they had stopped.  On 2026-12-04 one step
//! took STM2 2886 deg. in 40 s, straight through the target: a trace taken
//! halfway had the dip at 17.46 MHz for 17.5 MHz, -17.7 dB, and the tune
//! ended 1.7 MHz off.  The step was more than three times too long, as a
//! derivative taken over a 10 deg. test against a gear with 300 deg. of play
//! will make it.  So the traces taken during a step are read now -- without a fit,
//! since a capacitor that turns during the sweep is not the circuit a fit
//! assumes -- and the step is cut short once one of these is seen:
//!  - CrossedF0: the dip has crossed f0;
//!  - MovingAway: the dip has gone back from f0 more than half the way it
//!    came, or more than half its own width if it came no nearer;
//!  - GaveBack: |S11| at f0, having improved, has given back half the gain;
//!  - Blind: an STM of the tune has turned TestDeltaMax without a dip to read.
//! The STMs then stop where they are, and the tune goes on from there,
//! measured at rest as ever.  Stopping early costs an iteration; stopping
//! late is what went wrong.  Every threshold is a multiple of the trace's own
//! noise or width, or of the step itself: nothing to set per rig (user,
//! 2026-12-15).
#ifndef LCTUNERWATCH_H_
#define LCTUNERWATCH_H_

#include <complex>
#include <cmath>
#include <array>
#include <vector>
#include <algorithm>

namespace lctuner {

//! What one trace shows, read without a fit.
struct TraceReading {
    double rlAtF0 = NAN; //!< |S11| at the point nearest f0; NaN outside the sweep.
    double noise = 0.0; //!< 1-sigma of |S11| from point to point.
    bool dip = false; //!< a dip in the sweep, clear of both ends and of the noise.
    double dipFreq = NAN; //!< the middle of its span below half depth.
    double dipWidth = NAN; //!< the width of that span.
};

//! \a start and \a df in the unit of \a f0.
inline TraceReading readTrace(const std::complex<double> *trace, int len,
    double start, double df, double f0) {
    TraceReading r;
    if((len < 5) || !(df > 0.0))
        return r;
    std::vector<double> z(len);
    double mean = 0.0;
    int imin = 0;
    for(int i = 0; i < len; ++i) {
        z[i] = std::abs(trace[i]);
        mean += z[i];
        if(z[i] < z[imin])
            imin = i;
    }
    mean /= len;
    long i0 = lrint((f0 - start) / df);
    if((i0 >= 0) && (i0 < len))
        r.rlAtF0 = z[i0];
    //From second differences, which a slope or the slow ripple of a cable
    //leaves out: for white noise the median of |z[i+1] - 2z[i] + z[i-1]| is
    //0.6745 sqrt(6) sigma.  A dip a few points wide adds a few large ones,
    //which the median does not see.
    std::vector<double> d2(len - 2);
    for(int i = 1; i < len - 1; ++i)
        d2[i - 1] = std::fabs(z[i + 1] - 2.0 * z[i] + z[i - 1]);
    std::nth_element(d2.begin(), d2.begin() + d2.size() / 2, d2.end());
    r.noise = d2[d2.size() / 2] / (0.6745 * std::sqrt(6.0));
    //The dip as analyze() takes it: the points below halfway between the
    //minimum and the mean, here only those joined to the minimum.
    double half = 0.5 * (z[imin] + mean);
    int il = imin, ir = imin;
    while((il > 0) && (z[il - 1] < half))
        --il;
    while((ir < len - 1) && (z[ir + 1] < half))
        ++ir;
    if((il == 0) || (ir == len - 1))
        return r; //runs off the sweep: its middle may not be in it.
    //The deepest of 1000 points of pure noise lies 3.2 sigma below the mean.
    if( !(mean - z[imin] > 10.0 * r.noise))
        return r;
    r.dip = true;
    r.dipFreq = start + df * 0.5 * (il + ir);
    r.dipWidth = df * (ir - il + 1);
    return r;
}

struct MoveWatch {
    enum class Verdict {Go, CrossedF0, MovingAway, GaveBack, Blind};

    bool armed = false;
    bool stopped = false; //!< a verdict other than Go has been reached.
    double rlStart = NAN, rlBest = NAN; //!< |S11| at f0
    double offsetStart = NAN; //!< dip - f0, the first time a dip was read
    double widthStart = NAN;
    double distMin = NAN; //!< the dip's closest approach to f0
    //! The last dip found, read or not: a dip read in two traces in a row
    //! has not jumped between them.
    double dipPrev = NAN, widthPrev = NAN;
    std::array<double, 2> seenAt = {{0.0, 0.0}}; //!< STM angles at the last dip read
    double blindMax = 0.0; //!< [deg]
    std::array<bool, 2> used = {{true, true}}; //!< STMs whose angle counts for Blind

    //! At rest, from the trace the step was computed on.
    //! \param[in] used_ false for an STM the tune does not turn: turned by
    //! somebody else, it says nothing about how far the step has gone.
    void arm(const TraceReading &r, double f0, const std::array<double, 2> &angles, double blind_max,
        const std::array<bool, 2> &used_ = {{true, true}}) {
        *this = MoveWatch();
        armed = true;
        blindMax = blind_max;
        used = used_;
        seenAt = angles;
        update(r, f0, angles);
    }
    //! One trace taken during the step.
    Verdict update(const TraceReading &r, double f0, const std::array<double, 2> &angles) {
        Verdict v = Verdict::Go;
        //A dip that has jumped is another feature, or noise, until it is
        //found where it now is again.  The dip moves on by much less than its
        //width from one sweep to the next (12-04: 0.02 MHz against 0.2 MHz).
        bool read = r.dip;
        if(read && std::isfinite(dipPrev) &&
                (std::fabs(r.dipFreq - dipPrev) > std::max(r.dipWidth, widthPrev)))
            read = false;
        if(r.dip) {
            dipPrev = r.dipFreq;
            widthPrev = r.dipWidth;
        }
        if(read) {
            seenAt = angles;
            double offset = r.dipFreq - f0, dist = std::fabs(offset);
            if( !std::isfinite(offsetStart)) {
                offsetStart = offset;
                widthStart = r.dipWidth;
                distMin = dist;
            }
            else {
                //Only from a start clearly off f0: a dip that starts at f0
                //is on either side of it by noise alone.
                if((offset * offsetStart < 0.0) && (std::fabs(offsetStart) > 0.5 * widthStart))
                    v = Verdict::CrossedF0;
                distMin = std::min(distMin, dist);
                double back = dist - distMin;
                if((v == Verdict::Go) &&
                        (back > std::max(0.5 * (std::fabs(offsetStart) - distMin), 0.5 * r.dipWidth)))
                    v = Verdict::MovingAway;
            }
        }
        else {
            double travel = 0.0;
            for(int i: {0, 1}) {
                if(used[i])
                    travel = std::max(travel, std::fabs(angles[i] - seenAt[i]));
            }
            if(travel > blindMax)
                v = Verdict::Blind;
        }
        if(std::isfinite(r.rlAtF0)) {
            if( !std::isfinite(rlStart))
                rlStart = rlBest = r.rlAtF0;
            rlBest = std::min(rlBest, r.rlAtF0);
            //Linear |S11|, in which the noise is the same at every depth.  The
            //best of a few hundred readings lies some 3 sigma below the truth
            //by noise alone, so a change counts once it is 8 sigma: one point
            //of noise then fakes it about once in 10^6 traces.
            double gain = rlStart - rlBest;
            double floor = 8.0 * r.noise;
            if((v == Verdict::Go) && (gain > floor) &&
                    (r.rlAtF0 - rlBest > std::max(0.5 * gain, floor)))
                v = Verdict::GaveBack;
        }
        if(v != Verdict::Go)
            stopped = true;
        return v;
    }
    static const char *describe(Verdict v) {
        switch(v) {
        case Verdict::CrossedF0: return "the dip crossed f0";
        case Verdict::MovingAway: return "the dip is moving away from f0";
        case Verdict::GaveBack: return "|S11| at f0 gave back half of its gain";
        case Verdict::Blind: return "no dip to read";
        default: return "";
        }
    }
};

} //namespace lctuner

#endif /* LCTUNERWATCH_H_ */
