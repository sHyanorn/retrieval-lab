// Extracts exported Go stdlib declarations: query = first sentence without the name, document = rest of the comment, signature and body.
package main

import (
	"bytes"
	"encoding/json"
	"go/ast"
	"go/doc"
	"go/parser"
	"go/printer"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

func main() {
	root := os.Args[1]
	enc := json.NewEncoder(os.Stdout)
	word := regexp.MustCompile(`\w+`)
	filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err != nil || !d.IsDir() {
			return nil
		}
		if b := d.Name(); b == "testdata" || b == "internal" || b == "vendor" || b == "cmd" {
			return fs.SkipDir
		}
		fset := token.NewFileSet()
		pkgs, _ := parser.ParseDir(fset, p, func(i fs.FileInfo) bool { return !strings.HasSuffix(i.Name(), "_test.go") }, parser.ParseComments)
		rel, _ := filepath.Rel(root, p)
		seen := map[string]bool{}
		for _, pkg := range pkgs {
			for _, f := range pkg.Files {
				for _, dl := range f.Decls {
					fn, ok := dl.(*ast.FuncDecl)
					if !ok || fn.Doc == nil || !fn.Name.IsExported() {
						continue
					}
					text := strings.TrimSpace(fn.Doc.Text())
					first := doc.Synopsis(text)
					rest := strings.TrimSpace(strings.TrimPrefix(strings.Join(strings.Fields(text), " "), first))
					q := strings.TrimSpace(strings.ReplaceAll(first, fn.Name.Name, ""))
					if len(word.FindAllString(q, -1)) < 6 || len(rest) < 80 {
						continue
					}
					recv := ""
					if fn.Recv != nil {
						var b bytes.Buffer
						printer.Fprint(&b, fset, fn.Recv.List[0].Type)
						recv = strings.Trim(b.String(), "*") + "."
					}
					id := rel + "." + recv + fn.Name.Name
					if seen[id] {
						continue
					}
					seen[id] = true
					fn.Doc = nil
					var b bytes.Buffer
					printer.Fprint(&b, fset, fn)
					enc.Encode(map[string]string{"id": strings.ReplaceAll(id, " ", ""), "title": rel + " " + recv + fn.Name.Name, "text": rest, "code": b.String(), "query": q})
				}
			}
		}
		return nil
	})
}
