package driver

import (
	"cmp"
	"slices"
)

// AtLeastCeiling is the reason given with a capacity of at least the
// round's ceiling.
const AtLeastCeiling = "every run at the ceiling met the SLO: the capacity is at least the ceiling"

// Capacity searches for the highest rate that meets the SLO as the serving
// protocol sets it (BENCHMARKS.md, Serving protocol, Runs), from cest, the
// server's vCPUs over the mean time per query in process, running no rate
// above ceiling when it is positive (D048). meets runs one run at a rate as
// repetition rep, 1 or, where a rate runs three times, 1 to 3, and says
// whether it met the SLO; it runs an invalid run again itself, and a rate
// invalid three times misses. Capacity returns the capacity, or 0 and the
// reason there is none; a capacity of at least the ceiling comes with
// AtLeastCeiling. With a capacity it also returns the highest rate run
// below it that missed the SLO, 0 if none did (D062).
func Capacity(cest, ceiling float64, meets func(rate float64, rep int) bool) (capacity float64, reason string, missed float64) {
	bound := 3 * cest
	if ceiling > 0 && ceiling < bound {
		bound = ceiling
	}
	met := map[float64]bool{}
	try := func(r float64) bool {
		r = min(r, bound)
		if m, ok := met[r]; ok {
			return m
		}
		met[r] = meets(r, 1)
		return met[r]
	}
	// lowest is the index in rates of the lowest rate run that met the
	// SLO, -1 if none did.
	lowest := func(rates []float64) int { return slices.IndexFunc(rates, func(r float64) bool { return met[r] }) }
	// Factors of cest in fifths, so that 3 is reached exactly: 0.4 to 1.2
	// once each, then upward by 0.2 while the highest run meets the SLO, up
	// to 3, each rate held to the bound.
	highest := false
	for n := 2; n <= 6; n++ {
		highest = try(float64(n) / 5 * cest)
	}
	for n := 7; highest && slices.Max(keys(met)) < bound; n++ {
		highest = try(float64(n) / 5 * cest)
	}
	// Downward while no rate run meets it, halving down to 0.05 (D062).
	for f := 0.2; f >= 0.05 && lowest(keys(met)) < 0; f /= 2 {
		try(f * cest)
	}
	rates := keys(met)
	lo := lowest(rates)
	if lo < 0 {
		return 0, "no rate down to 0.05 times the estimate meets the SLO", 0
	}
	// r1 is the lowest rate run that misses the SLO above the lowest that
	// meets it (D062).
	i := slices.IndexFunc(rates[lo:], func(r float64) bool { return !met[r] })
	if i >= 0 {
		i += lo
	}
	if i < 0 && bound < 3*cest {
		// Every rate from the lowest that met the SLO up to the ceiling met
		// it: three more runs there.
		all := true
		for rep := range 3 {
			all = meets(bound, rep+1) && all
		}
		if all {
			return bound, AtLeastCeiling, missedBelow(met, bound)
		}
		met[bound] = false
		i = len(rates) - 1
	}
	// Where a lower rate missed the SLO (lo > 0), the reasons say what
	// held above it.
	switch {
	case i < 0 && lo > 0:
		return 0, "no rate up to 3 times the estimate misses the SLO above the lowest that met it", 0
	case i < 0:
		return 0, "no rate up to 3 times the estimate misses the SLO", 0
	case i == lo:
		// The ceiling, the highest rate that met the SLO, missed it in its
		// three more runs, and no lower rate that met it is left.
		return 0, "no rate at or below the highest that met the SLO met it in three more runs", 0
	}
	r0, r1 := rates[i-1], rates[i]
	for range 2 {
		if mid := (r0 + r1) / 2; try(mid) {
			r0 = mid
		} else {
			r1 = mid
		}
	}
	// Confirmation, from r0 down to the lowest rate run that met the SLO.
	floor := rates[lo]
	rates = keys(met)
	for j := slices.Index(rates, r0); j >= 0 && rates[j] >= floor; j-- {
		all := true
		for rep := range 3 {
			all = meets(rates[j], rep+1) && all
		}
		if all {
			return rates[j], "", missedBelow(met, rates[j])
		}
	}
	return 0, "no rate at or below the highest that met the SLO met it in three more runs", 0
}

// missedBelow is the highest rate of met below c whose run missed the SLO,
// 0 if none did.
func missedBelow(met map[float64]bool, c float64) float64 {
	out := 0.0
	for r, m := range met {
		if !m && r < c && r > out {
			out = r
		}
	}
	return out
}

// keys returns the rates of met in ascending order.
func keys(met map[float64]bool) []float64 {
	out := make([]float64, 0, len(met))
	for r := range met {
		out = append(out, r)
	}
	slices.SortFunc(out, cmp.Compare[float64])
	return out
}
