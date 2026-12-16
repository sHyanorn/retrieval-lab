package driver

import (
	"errors"
	"fmt"
)

// Outcome is a configuration's outcome of the capacity step, as round.json
// and blocks.json record it (D050).
type Outcome struct {
	Name string `json:"name"`
	// Served names a configuration with a selection file as that file
	// names its selected one, "<model> <tier> <config>"; empty for others.
	Served string `json:"served,omitempty"`
	// CommonGroup is the configuration's first group: in round.json the
	// group of its record's runs at the common rates, and in blocks.json the
	// group whose lower rate gives its headline p99. Empty in r0.json.
	CommonGroup string `json:"common_group"`
	// CInProc is ServerCPUs over the mean time per query in process on
	// half A; 0 for a configuration that takes its C_est from another.
	CInProc     float64      `json:"c_inproc,omitempty"`
	Calibration *Calibration `json:"calibration,omitempty"`
	CEst        float64      `json:"c_est"`
	// CEstFrom names the configuration of this system whose C_est a
	// comparator (Qdrant) takes, without a calibration run of its own.
	CEstFrom  string  `json:"c_est_from,omitempty"`
	InProcess bool    `json:"p99_in_process_above_slo"`
	Capacity  float64 `json:"capacity"`
	AtLeast   bool    `json:"at_least_ceiling"`
	// Flagged: a run confirming the capacity counts flagged; the table
	// marks the capacity and leaves it out of comparisons.
	Flagged bool   `json:"capacity_flagged"`
	Reason  string `json:"reason,omitempty"`
	// MissedBelow is the highest rate run below the capacity that missed
	// the SLO, 0 if none did (D062).
	MissedBelow float64 `json:"missed_below,omitempty"`
}

// NoCEstFrom is the reason given with no capacity to a comparator whose
// configuration of this system has no C_est.
const NoCEstFrom = "the configuration it is compared with has no C_est"

// InProcessReason is the reason given with no capacity when the p99 in
// process exceeds the SLO.
const InProcessReason = "p99 in process above the SLO: no capacity"

// Calibrated runs o's calibration run at CalibrationFactor times
// o.CInProc, held to the ceiling, into dir, and sets o.Calibration and
// o.CEst from it (D050).
func (d *Driver) Calibrated(o *Outcome, dir string, vcpus int) error {
	if o.CInProc <= 0 || o.CEstFrom != "" {
		return fmt.Errorf("driver: %s has no C_inproc to calibrate from", o.Name)
	}
	c, cest, err := d.Calibrate(o.Name, dir, d.Clamp(CalibrationFactor*o.CInProc), vcpus)
	o.Calibration, o.CEst = &c, cest
	return err
}

// Search runs o's capacity step after its C_est is set (D050): a
// calibration run that gave no C_est ends the step with no capacity and
// no further run; a p99 in process above the SLO runs once at each of
// InProcessRates times C_est; otherwise the capacity search runs from
// C_est, whether the calibration run met its SLO or not (D062). Every
// rate is held to the ceiling.
func (d *Driver) Search(o *Outcome, dir string) error {
	switch {
	case o.CEst <= 0 && o.Calibration != nil:
		// No response or no CPU time in the calibration run's window: no
		// C_est, so no rate to run, the four of a p99 in process above
		// the SLO included.
		o.Reason = CalibrationNoCEst
		return nil
	case o.CEst <= 0 && o.CEstFrom != "":
		o.Reason = NoCEstFrom
		return nil
	case o.CEst <= 0:
		return fmt.Errorf("driver: %s has no C_est", o.Name)
	}
	switch {
	case o.InProcess:
		o.Reason = InProcessReason
		for j, f := range InProcessRates {
			if _, err := d.Measure(o.Name, dir, fmt.Sprintf("rate-%d", j+1), d.Clamp(f*o.CEst), 1); err != nil {
				return err
			}
		}
		return nil
	case o.Calibration == nil && o.CEstFrom == "":
		return errors.New("driver: " + o.Name + " has neither a calibration run nor a C_est from another configuration")
	}
	var err error
	o.Capacity, o.Reason, o.MissedBelow, o.Flagged, err = d.Capacity(o.Name, dir, o.CEst, d.Ceiling)
	o.AtLeast = o.Reason == AtLeastCeiling
	o.MissedBelow = o.Missed()
	return err
}

// Missed is the highest rate run below the capacity that missed the SLO,
// the calibration run's included (D062), 0 if none did or there is no
// capacity.
func (o Outcome) Missed() float64 {
	m := o.MissedBelow
	if c := o.Calibration; o.Capacity > 0 && c != nil && !c.Meets && c.Rate < o.Capacity && c.Rate > m {
		m = c.Rate
	}
	return m
}

// Clamp holds rate to the round's ceiling, when it has one (D048).
func (d *Driver) Clamp(rate float64) float64 {
	if d.Ceiling > 0 {
		return min(rate, d.Ceiling)
	}
	return rate
}
