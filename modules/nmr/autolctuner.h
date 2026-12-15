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
#ifndef AUTOLCTUNER_H_
#define AUTOLCTUNER_H_
//---------------------------------------------------------------------------
#include "secondarydriver.h"
#include "motor.h"
#include "networkanalyzer.h"
#include "lctunersearch.h"
#include "lctunerwatch.h"
#include <vector>
#include <array>
#include <utility>
//---------------------------------------------------------------------------
class Ui_FrmAutoLCTuner;
typedef QForm<QMainWindow, Ui_FrmAutoLCTuner> FrmAutoLCTuner;

class LCRFit;
class XLCRPlot;
class XRelayDriver;
/*
* Tunes the reflection at the target frequency to zero.
*/
class XAutoLCTuner : public XSecondaryDriver {
public:
	XAutoLCTuner(const char *name, bool runtime,
		Transaction &tr_meas, const shared_ptr<XMeasure> &meas);
	virtual ~XAutoLCTuner();

	//! Shows all forms belonging to driver
	virtual void showForms();
protected:

    //! One record taken while an axis is being rotated through: keeps the
    //! point, and when the run is over decides whether the trajectory is
    //! usable.  Always throws, like every other stage of analyze().
    void scanContinue(Transaction &tr, const Snapshot &shot_this,
        const Snapshot &shot_others, const Snapshot &shot_na, double f0);
    //! One record taken while a Newton step is under way: reads the trace
    //! and decides whether the STMs are to stop (lctunerwatch.h).
    void watchMove(Transaction &tr, const Snapshot &shot_na);
	//! This function is called when a connected driver emit a signal
	virtual void analyze(Transaction &tr, const Snapshot &shot_emitter,
		const Snapshot &shot_others,
		XDriver *emitter);
	//! This function is called after committing XPrimaryDriver::analyzeRaw() or XSecondaryDriver::analyze().
	//! This might be called even if the record is invalid (time() == false).
	virtual void visualize(const Snapshot &shot);
	//! Checks if the connected drivers have valid time stamps.
	//! \return true if dependency is resolved.
	//! This function must be reentrant unlike analyze().
	virtual bool checkDependency(const Snapshot &shot_this,
		const Snapshot &shot_emitter, const Snapshot &shot_others,
		XDriver *emitter) const;
public:
	const shared_ptr<XItemNode<XDriverList, XMotorDriver> > &stm1() const {return m_stm1;}
	const shared_ptr<XItemNode<XDriverList, XMotorDriver> > &stm2() const {return m_stm2;}
	const shared_ptr<XItemNode<XDriverList, XNetworkAnalyzer> > &netana() const {return m_netana;}
    //! Switches the external RF relays to the network analyzer while tuning:
    //! an STM by bit 0 of its AUX output, or a relay driver by its channel 1.
    const shared_ptr<XItemNode<XDriverList, XMotorDriver, XRelayDriver> > &relayDriver() const {return m_relayDriver;}

	/// Target frequency [MHz]
	const shared_ptr<XBoolNode> &tuning() const {return m_tuning;}
	const shared_ptr<XBoolNode> &succeeded() const {return m_succeeded;}
	const shared_ptr<XDoubleNode> &target() const {return m_target;}
	const shared_ptr<XDoubleNode> &reflectionTargeted() const {return m_reflectionTargeted;}
	const shared_ptr<XDoubleNode> &reflectionRequired() const {return m_reflectionRequired;}
	const shared_ptr<XBoolNode> &useSTM1() const {return m_useSTM1;}
	const shared_ptr<XBoolNode> &useSTM2() const {return m_useSTM2;}
	const shared_ptr<XTouchableNode> &abortTuning() const {return m_abortTuning;}
    const shared_ptr<XDoubleNode> &backlushMinusTh() const {return m_backlushMinusTh;}
    const shared_ptr<XDoubleNode> &backlushPlusTh() const {return m_backlushPlusTh;}
    const shared_ptr<XIntNode> &timeMax() const {return m_timeMax;}
    //! Hand over to a continuous scan when the step-by-step search has stopped
    //! improving but already knows the capacitance derivatives.  Off by
    //! default: it rotates an axis through in one run, which is a motion the
    //! stepwise search never makes.
    const shared_ptr<XBoolNode> &scanAssist() const {return m_scanAssist;}
    //! 0: Newton, both STMs at once, measuring them afresh before every step.
    //! 1: Alternate, one STM at a time, as by hand.  2: Servo, both STMs at
    //! once.  1 and 2 see through backlash (lctunersearch.h) and need both STMs.
    const shared_ptr<XComboNode> &searchMode() const {return m_searchMode;}
    const shared_ptr<XIntNode> &origBackMax() const {return m_origBackMax;}
    const shared_ptr<XComboNode> &fitFunc() const {return m_fitFunc;}
    const shared_ptr<XDoubleNode> &backlashRecoveryFactor() const {return m_backlashRecoveryFactor;}
    //! Time to wait for the external RF relays to throw before tuning() is
    //! cleared, i.e. before a sweep is allowed to switch the pulser back on. [ms]
    const shared_ptr<XIntNode> &relaySettleTime() const {return m_relaySettleTime;}

    //holds preset angles for faster tuning.
    const shared_ptr<XTouchableNode> &addPresetAngles() const {return m_addPresetAngles;}
    const shared_ptr<XDoubleNode> &trustPresetAnglesInPercent() const {return m_trustPresetAnglesInPercent;} //[%]
    const shared_ptr<XStringNode> &descPresetAngles() const {return m_descPresetAngles;}
    //! Record the achieved angles into descPresetAngles() after every
    //! successful tune, keeping at most presetMaxRows() roughly evenly spaced
    //! entries.  Off by default: it rewrites descPresetAngles(), which is
    //! otherwise entirely under the user's control.
    const shared_ptr<XBoolNode> &presetAutoSave() const {return m_presetAutoSave;}
    const shared_ptr<XUIntNode> &presetMaxRows() const {return m_presetMaxRows;}

	class Payload : public XSecondaryDriver::Payload {
	public:
        void resetToFirstStage() {
            fitOrig.reset();
            fitRotated.reset();
            clearSTMDelta();
            deltaC1perDeltaSTM.fill(0.0);
            deltaC2perDeltaSTM.fill(0.0);
            searchLog.reset();
            fitLast.reset();
        }
        void clearSTMDelta() {
            for(int i: {0,1})
                stmDelta[i] = lastDirection(i) * 1e-10;
        }
        shared_ptr<const LCRFit> fitOrig; //snapshot-immutable: only rebuilt via make_shared and read via const accessors.
        shared_ptr<const LCRFit> fitRotated; //pointer-to-const: shared with live Snapshots; publish fresh objects only.
        std::array<double, 2> stmBacklash; //[deg]
        std::array<double, 2> stmTrustArea; //[deg]
        XTime timeSTMChanged; //STM positions will move to \a targetSTMValues.
        std::array<double, 2> targetSTMValues; //[deg]
        //! Where analyze() read the STMs, this record.  visualize() drives an
        //! STM by its target's difference from this, never from a fresh
        //! readout: one still turning has moved on from where analyze() saw
        //! it, and that difference went out as a move back to there.
        std::array<double, 2> positionsSeen = {{0.0, 0.0}}; //[deg]
        double smallestRLAtF0; //0 < RL < 1
        //! Deepest fitted dip (|RL| at the fitted resonance, plus its error)
        //! since the last reset.  Progress on its own, but never a place to
        //! roll back to: that stays bestSTMValues, the best at f0.
        double smallestRLMin = 1.0;
        std::array<double, 2> bestSTMValues; //[deg]
        static constexpr double TestDeltaFirst = 10; //[deg]
        static constexpr double TestDeltaMax = 720; //[deg]
        static constexpr double DeltaMax = 6 * 360; //[deg]
        std::array<double, 2> stmDelta; //[deg], +:CW, -:CCW.
        int lastDirection(size_t i) const {return (stmDelta[i] > 0) ? 1 : -1;} //+:CW, -:CCW.
        std::array<double, 2> deltaC1perDeltaSTM; //[F/deg.]
        std::array<double, 2> deltaC2perDeltaSTM; //[F/deg.]

        //! The Alternate and Servo searches (searchMode() 1, 2): all they have
        //! seen and done, which is all they keep (lctuner::next()).  Empty,
        //! not null, once the search has begun: the preset angles are then
        //! behind it.  Pointer-to-const: a fresh log is published every step.
        shared_ptr<const lctuner::Log> searchLog;
        //! The last fit fed to a search.  The next fit starts from it and so
        //! keeps its L1: a fresh LCRFit takes L1 = 50 Ohm/(2 pi f) at the dip,
        //! and C1s fitted against two different L1 do not compare.
        shared_ptr<const LCRFit> fitLast;
        //! This record's targets are a search step's, which drives an STM by
        //! however little (visualize()).
        bool searchMoved = false;

        //! The continuous-scan phase.  -1 when it is not running; otherwise
        //! the axis being rotated through, with the traces taken DURING the
        //! motion kept instead of discarded.
        int scanAxis = -1;
        int scanDir = 1;
        double scanSpan = 0.0; //[deg] how far the run was asked to go
        //! (angle [deg], |S11| at f0) for this run, pointer-to-const because a
        //! Payload is shallow-copied into every live Snapshot: a fresh vector
        //! is published, never mutated in place.
        shared_ptr<const std::vector<std::pair<double, double>>> scanPoints;
        //! Analyses since smallestRLAtF0 last fell.  What "stuck" means.
        int noImprovement = 0;
        //! The watch over a Newton step while the STMs turn (lctunerwatch.h).
        //! Armed when the step goes out, disarmed once they are at rest.
        lctuner::MoveWatch moveWatch;
        //! This record's trace says the step has gone far enough: visualize()
        //! stops the STMs.  Set again every record until they have stopped.
        bool stopSTMs = false;
		XTime started;
        int iterationCount;
        bool isTargetAbondoned;
        int taintedCount;
        int residue_offset;
        double sor;
	};
private:
	const shared_ptr<XItemNode<XDriverList, XMotorDriver> > m_stm1, m_stm2;
	const shared_ptr<XItemNode<XDriverList, XNetworkAnalyzer> > m_netana;
    const shared_ptr<XItemNode<XDriverList, XMotorDriver, XRelayDriver> > m_relayDriver;

	const shared_ptr<XBoolNode> m_tuning;
	const shared_ptr<XBoolNode> m_succeeded;
	const shared_ptr<XDoubleNode> m_target;
	const shared_ptr<XDoubleNode> m_reflectionTargeted;
	const shared_ptr<XDoubleNode> m_reflectionRequired;
	const shared_ptr<XBoolNode> m_useSTM1, m_useSTM2;
	const shared_ptr<XTouchableNode> m_abortTuning;
    const shared_ptr<XStringNode> m_status;
    const shared_ptr<XDoubleNode> m_backlushMinusTh, m_backlushPlusTh;
    const shared_ptr<XIntNode> m_timeMax, m_origBackMax;
    const shared_ptr<XBoolNode> m_scanAssist;
    const shared_ptr<XComboNode> m_searchMode;
    const shared_ptr<XComboNode> m_fitFunc;
    const shared_ptr<XDoubleNode> m_backlashRecoveryFactor;
    const shared_ptr<XIntNode> m_relaySettleTime;
    const shared_ptr<XStringNode> m_l1, m_r1, m_r2, m_c1, m_c2;

    //holds preset angles for faster tuning.
    const shared_ptr<XTouchableNode> m_addPresetAngles;
    const shared_ptr<XDoubleNode> m_trustPresetAnglesInPercent;
    const shared_ptr<XStringNode> m_descPresetAngles;
    const shared_ptr<XBoolNode> m_presetAutoSave;
    const shared_ptr<XUIntNode> m_presetMaxRows;

    //! Insert (freq, angles) into a preset-angle table, drop near-duplicates,
    //! and thin it back to `maxrows` while keeping the spacing as even as
    //! possible.  Pure text in, text out, so it can be reasoned about on its
    //! own; see the comment on the definition for why each rule is there.
    static XString updatePresetAngleTable(const XString &table, double freq,
        double stm1, double stm2, bool has_stm2, unsigned int maxrows);


    std::deque<xqcon_ptr> m_conUIs;

    shared_ptr<Listener> m_lsnOnTargetChanged, m_lsnOnAbortTouched, m_lsnOnStatusOut, m_lsnOnAddPresetAngles;
    //! Set by onTargetChanged(), drawn into by analyze() and taken away by
    //! clearUIAndPlot(), each on its own thread: only ever touched under
    //! m_lcrPlotMutex.
    shared_ptr<XLCRPlot> m_lcrPlot;
    XMutex m_lcrPlotMutex;
    shared_ptr<XLCRPlot> lcrPlot() {
        XScopedLock<XMutex> lock(m_lcrPlotMutex);
        return m_lcrPlot;
    }

	const qshared_ptr<FrmAutoLCTuner> m_form;

	void onTargetChanged(const Snapshot &shot, XValueNodeBase *);
	void onAbortTuningTouched(const Snapshot &shot, XTouchableNode *);
    void onStatusChanged(const Snapshot &shot, XValueNodeBase *);
    void onAddPresetAnglesTouched(const Snapshot &shot, XTouchableNode *);

	void determineNextC(double &deltaC1, double &deltaC2,
		double x, double x_err,
		double y, double y_err,
		double dxdC1, double dxdC2,
		double dydC1, double dydC2);
    [[noreturn]] void abortTuningFromAnalyze(Transaction &tr, double rl_at_f0, XString &&message);
    //! One step of the Alternate or Servo search, from \a fit.  Always throws.
    [[noreturn]] void searchStep(Transaction &tr, const shared_ptr<LCRFit> &fit,
        bool reliable, double f0, double rl_at_f0, XString &&message);
    [[noreturn]] void rollBack(Transaction &tr, XString &&message);
    void clearUIAndPlot(Transaction &tr);
    //! The external RF relays to the network analyzer (true) or back.
    void routeRFRelays(const Snapshot &shot_this, bool to_vna);
};



#endif /* AUTOLCTUNER_H_ */
