//go:build linux

package driver

import (
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"syscall"
	"unsafe"
)

// Files returns every regular file under the roots, a directory or a file
// each, a symbolic link to one followed, in walk order; a root with no
// regular file is an error.
func Files(roots ...string) ([]string, error) {
	var out []string
	for _, root := range roots {
		root, err := filepath.EvalSymlinks(root)
		if err != nil {
			return nil, err
		}
		n := len(out)
		err = filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
			if err == nil && d.Type().IsRegular() {
				out = append(out, path)
			}
			return err
		})
		if err != nil {
			return nil, err
		}
		if len(out) == n {
			return nil, fmt.Errorf("driver: %s holds no regular file", root)
		}
	}
	return out, nil
}

const fadvDontNeed = 4 // POSIX_FADV_DONTNEED on Linux

// DropCache applies posix_fadvise(POSIX_FADV_DONTNEED) to each whole file,
// as the working-set run does before it starts the server.
func DropCache(files []string) error {
	for _, p := range files {
		f, err := os.Open(p)
		if err != nil {
			return err
		}
		_, _, e := syscall.Syscall6(syscall.SYS_FADVISE64, f.Fd(), 0, 0, fadvDontNeed, 0, 0)
		f.Close() //nolint:errcheck // read-only
		if e != 0 {
			return fmt.Errorf("driver: fadvise %s: %w", p, e)
		}
	}
	return nil
}

// Resident counts with mincore the pages of the files that are in memory,
// and the pages they span.
func Resident(files []string) (resident, total int64, err error) {
	page := int64(os.Getpagesize())
	for _, p := range files {
		f, err := os.Open(p)
		if err != nil {
			return 0, 0, err
		}
		st, err := f.Stat()
		if err != nil || st.Size() == 0 {
			f.Close() //nolint:errcheck // read-only
			if err != nil {
				return 0, 0, err
			}
			continue
		}
		m, err := syscall.Mmap(int(f.Fd()), 0, int(st.Size()), syscall.PROT_READ, syscall.MAP_SHARED)
		f.Close() //nolint:errcheck // the mapping outlives the descriptor
		if err != nil {
			return 0, 0, fmt.Errorf("driver: map %s: %w", p, err)
		}
		n := (st.Size() + page - 1) / page
		vec := make([]byte, n)
		_, _, e := syscall.Syscall(syscall.SYS_MINCORE, uintptr(unsafe.Pointer(&m[0])), uintptr(len(m)), uintptr(unsafe.Pointer(&vec[0])))
		if err := syscall.Munmap(m); err != nil {
			return 0, 0, err
		}
		if e != 0 {
			return 0, 0, fmt.Errorf("driver: mincore %s: %w", p, e)
		}
		for _, b := range vec {
			resident += int64(b & 1)
		}
		total += n
	}
	return resident, total, nil
}
