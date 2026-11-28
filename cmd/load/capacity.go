package main

import (
	"cmp"
	"slices"
)

// capacity searches for the highest rate that meets the SLO as the serving
// protocol sets it (BENCHMARKS.md, Serving protocol, Runs), from cest, the
// server's vCPUs over the mean time per query in process. meets runs one
// run at a rate as repetition rep, 1 or, where a rate runs three times, 1
// to 3, and says whether it met the SLO; it runs an invalid run again
// itself, and a rate invalid three times misses. capacity returns the
// capacity, or 0 and the reason there is none.
func capacity(cest float64, meets func(rate float64, rep int) bool) (float64, string) {
	met := map[float64]bool{}
	try := func(r float64) bool {
		met[r] = meets(r, 1)
		return met[r]
	}
	// Factors of cest in fifths, so that 3 is reached exactly: 0.4 to 1.2
	// once each, then upward by 0.2 while the highest run meets the SLO, up
	// to 3.
	n, highest := 2, false
	for ; n <= 6; n++ {
		highest = try(float64(n) / 5 * cest)
	}
	for n = 7; highest && n <= 15; n++ {
		highest = try(float64(n) / 5 * cest)
	}
	// Downward while the lowest run misses it, halving down to 0.05.
	for f := 0.2; f >= 0.05 && !met[slices.Min(keys(met))]; f /= 2 {
		try(f * cest)
	}
	rates := keys(met)
	i := slices.IndexFunc(rates, func(r float64) bool { return !met[r] })
	switch {
	case i < 0:
		return 0, "no rate up to 3 times the estimate misses the SLO"
	case i == 0:
		return 0, "no rate down to 0.05 times the estimate meets the SLO"
	}
	r0, r1 := rates[i-1], rates[i]
	for range 2 {
		if mid := (r0 + r1) / 2; try(mid) {
			r0 = mid
		} else {
			r1 = mid
		}
	}
	rates = keys(met)
	for j := slices.Index(rates, r0); j >= 0; j-- {
		all := true
		for rep := range 3 {
			all = meets(rates[j], rep+1) && all
		}
		if all {
			return rates[j], ""
		}
	}
	return 0, "no rate at or below the highest that met the SLO met it in three more runs"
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
