package store

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
)

// ReadIDs returns the document ID of each row of build directory dir.
func ReadIDs(dir string) ([]string, error) { return readIDs(filepath.Join(dir, IDs)) }

// ReadRows returns the rows of build directory dir: each row's document ID
// and the document vectors, read into memory, with their dimension.
func ReadRows(dir string) (ids []string, vecs []float32, dim int, err error) {
	ids, err = ReadIDs(dir)
	if err != nil {
		return nil, nil, 0, err
	}
	raw, err := os.ReadFile(filepath.Join(dir, Vectors))
	if err != nil {
		return nil, nil, 0, err
	}
	if len(raw)%(4*len(ids)) != 0 {
		return nil, nil, 0, fmt.Errorf("%s: %d bytes for %d rows", Vectors, len(raw), len(ids))
	}
	vecs = make([]float32, len(raw)/4)
	for i := range vecs {
		vecs[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
	}
	return ids, vecs, len(vecs) / len(ids), nil
}
