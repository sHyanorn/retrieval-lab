// The Lucene comparator of the serving stage (D027, D060), in process: Lucene
// 10.5.0 through Anserini 2.3.0's fat jar on JDK 21. Run it as a single-file
// program with the jar on the class path and the JVM flags of Anserini's
// bin/run.sh (--add-modules jdk.incubator.vector
// --enable-native-access=ALL-UNNAMED), the heap fixed by -Xms equal to -Xmx:
//
//   java -cp anserini-2.3.0-fatjar.jar <flags> Harness.java COMMAND ...
//
// index-hnsw --build DIR --kind float32|int8 --seed S --threads N
//            [--merge-workers W] --out DIR
//   Indexes the rows of a build directory of cmd/build (vectors.f32 and docid)
//   as Anserini's IndexHnswDenseVectors does with -M 16 -efC 200 -optimize:
//   each row a document with the fields of its DenseVectorDocumentGenerator,
//   Lucene104Codec with the HNSW format of the kind, wrapped as Anserini wraps
//   it, a default IndexWriterConfig, N threads adding documents, then
//   forceMerge(1). W (default N) threads merge the graphs: with W above 1 the
//   format gets W merge workers and a pool of W threads, so that every merge,
//   forceMerge(1)'s included, builds its graph on W threads
//   (ConcurrentHnswMerger); W = 1 is Lucene's default and Anserini's, one
//   thread. The levels are drawn from S (HnswGraphBuilder.randSeed), which
//   each merge worker starts from. Writes OUT.json: the seconds of the build,
//   of adding the documents and of forceMerge(1), the JVM's peak heap and the
//   process's peak RSS.
// index-bm25 --data DIR --out DIR
//   Indexes a BEIR corpus as Anserini's beir-v1.0.0-<name>.flat regression
//   does: IndexCollection, BeirFlatCollection, DefaultLuceneDocumentGenerator,
//   one thread, -storePositions -storeDocvectors -storeRaw.
// search-hnsw --index DIR --queries DIR [--qids FILE] --ef LIST [--k 10]
//            [--passes 8] [--discard 4] --out DIR
// search-bm25 --index DIR --data DIR [--qids FILE] --k K [--passes 8]
//            [--discard 4] --out DIR
//   Search every query, one at a time on the calling thread (an IndexSearcher
//   without an executor), --passes times, and time each with System.nanoTime
//   from the query (its vector, or its text) to the document IDs: as
//   Anserini's HnswDenseSearcher and SearchCollection with -bm25 -removeQuery
//   search, sorted by score and then ID, the IDs read from stored fields, the
//   query's own document left out of BM25's hits. The first --discard passes
//   are left out of the times. Per ef (or for BM25 once), the run of the last
//   pass and the times of the others; summary.json holds the JVM, its heap
//   and collector, and the process's CPU affinity. Per ef, KEY.jsonl also
//   holds the times in the records of cmd/serve -times
//   (internal/serve.TimeRecord) of the last discarded pass and the timed
//   ones, numbered from 0 (with the defaults, passes 3 to 7 as 0 to 4, so
//   that D045's reader, which leaves out pass 0, keeps passes 4 to 7),
//   config --config (default lucene-KEY), seed --seed (default 0), the whole
//   time as total_ns and the stages 0.
// exact --index DIR --queries DIR [--qids FILE] [--k 10] --run FILE
//   Scores every stored vector of the index for each query with the field's
//   similarity, for the check of D060 against this system's exact search.
//
// Scores are printed as the shortest decimals that read back as the same
// float32; BM25's run also as Anserini prints it, its ties adjusted.

import io.anserini.analysis.DefaultEnglishAnalyzer;
import io.anserini.index.Constants;
import io.anserini.index.IndexCollection;
import io.anserini.index.codecs.DelegatingKnnVectorsFormat;
import io.anserini.search.query.BagOfWordsQueryGenerator;
import java.io.BufferedWriter;
import java.io.IOException;
import java.lang.management.ManagementFactory;
import java.lang.management.MemoryPoolMXBean;
import java.lang.management.MemoryType;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.PriorityQueue;
import java.util.TreeMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;
import org.apache.lucene.analysis.Analyzer;
import org.apache.lucene.codecs.KnnVectorsFormat;
import org.apache.lucene.codecs.lucene104.Lucene104Codec;
import org.apache.lucene.codecs.lucene104.Lucene104HnswScalarQuantizedVectorsFormat;
import org.apache.lucene.codecs.lucene99.Lucene99HnswVectorsFormat;
import org.apache.lucene.document.BinaryDocValuesField;
import org.apache.lucene.document.Document;
import org.apache.lucene.document.Field;
import org.apache.lucene.document.KnnFloatVectorField;
import org.apache.lucene.document.StringField;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.FieldInfo;
import org.apache.lucene.index.FloatVectorValues;
import org.apache.lucene.index.IndexWriter;
import org.apache.lucene.index.IndexWriterConfig;
import org.apache.lucene.index.KnnVectorValues;
import org.apache.lucene.index.LeafReaderContext;
import org.apache.lucene.index.StoredFields;
import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.search.DocIdSetIterator;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.KnnFloatVectorQuery;
import org.apache.lucene.search.Query;
import org.apache.lucene.search.ScoreDoc;
import org.apache.lucene.search.Sort;
import org.apache.lucene.search.SortField;
import org.apache.lucene.search.TopDocs;
import org.apache.lucene.search.similarities.BM25Similarity;
import org.apache.lucene.store.FSDirectory;
import org.apache.lucene.util.BytesRef;
import org.apache.lucene.util.Version;
import org.apache.lucene.util.hnsw.HnswGraphBuilder;
import org.apache.lucene.util.quantization.QuantizedByteVectorValues.ScalarEncoding;

public class Harness {
  static final int M = 16;
  static final int EF_CONSTRUCTION = 200;
  // HnswDenseSearcher's and SearchCollection's BREAK_SCORE_TIES_BY_DOCID.
  static final Sort BY_SCORE_THEN_ID =
      new Sort(SortField.FIELD_SCORE, new SortField(Constants.ID, SortField.Type.STRING_VAL));

  public static void main(String[] argv) throws Exception {
    if (argv.length == 0) {
      fail("usage: Harness index-hnsw|index-bm25|search-hnsw|search-bm25|exact [flags]");
    }
    Map<String, String> a = flags(Arrays.copyOfRange(argv, 1, argv.length));
    switch (argv[0]) {
      case "index-hnsw" -> indexHnsw(a);
      case "index-bm25" -> indexBm25(a);
      case "search-hnsw" -> searchHnsw(a);
      case "search-bm25" -> searchBm25(a);
      case "exact" -> exact(a);
      default -> fail("unknown command " + argv[0]);
    }
  }

  static void fail(String msg) {
    System.err.println(msg);
    System.exit(2);
  }

  static Map<String, String> flags(String[] args) {
    Map<String, String> m = new HashMap<>();
    for (int i = 0; i < args.length; i += 2) {
      if (!args[i].startsWith("--") || i + 1 >= args.length) {
        fail("bad flag " + args[i]);
      }
      m.put(args[i].substring(2), args[i + 1]);
    }
    return m;
  }

  static String need(Map<String, String> a, String k) {
    String v = a.get(k);
    if (v == null) {
      fail("missing --" + k);
    }
    return v;
  }

  static int intFlag(Map<String, String> a, String k, int def) {
    return a.containsKey(k) ? Integer.parseInt(a.get(k)) : def;
  }

  // ---- index-hnsw

  static void indexHnsw(Map<String, String> a) throws Exception {
    Path build = Path.of(need(a, "build"));
    String kind = need(a, "kind");
    long seed = Long.parseLong(need(a, "seed"));
    int threads = intFlag(a, "threads", 8);
    int mergeWorkers = intFlag(a, "merge-workers", threads);
    if (threads < 1 || mergeWorkers < 1) {
      fail("--threads and --merge-workers must be at least 1");
    }
    Path out = Path.of(need(a, "out"));
    List<String> ids = Files.readAllLines(build.resolve("docid"), StandardCharsets.UTF_8);
    Path vecPath = build.resolve("vectors.f32");
    long bytes = Files.size(vecPath);
    if (ids.isEmpty() || bytes % (4L * ids.size()) != 0) {
      fail(vecPath + ": " + bytes + " bytes for " + ids.size() + " rows");
    }
    int dim = (int) (bytes / (4L * ids.size()));
    if (!kind.equals("float32") && !kind.equals("int8")) {
      fail("kind " + kind + ": want float32 or int8");
    }
    // The format refuses a pool with one worker.
    ExecutorService mergePool = mergeWorkers > 1 ? Executors.newFixedThreadPool(mergeWorkers) : null;
    KnnVectorsFormat format =
        kind.equals("float32")
            ? (mergePool == null
                ? new Lucene99HnswVectorsFormat(M, EF_CONSTRUCTION)
                : new Lucene99HnswVectorsFormat(M, EF_CONSTRUCTION, mergeWorkers, mergePool))
            : (mergePool == null
                ? new Lucene104HnswScalarQuantizedVectorsFormat(M, EF_CONSTRUCTION)
                // UNSIGNED_BYTE is the encoding of the two-argument constructor.
                : new Lucene104HnswScalarQuantizedVectorsFormat(
                    ScalarEncoding.UNSIGNED_BYTE, M, EF_CONSTRUCTION, mergeWorkers, mergePool));
    HnswGraphBuilder.randSeed = seed;
    IndexWriterConfig config =
        new IndexWriterConfig()
            .setCodec(
                new Lucene104Codec() {
                  @Override
                  public KnnVectorsFormat getKnnVectorsFormatForField(String field) {
                    return new DelegatingKnnVectorsFormat(format, 4096);
                  }
                });
    if (Files.exists(out)) {
      fail(out + " exists");
    }
    long start = System.nanoTime();
    long added;
    try (FSDirectory dir = FSDirectory.open(out);
        IndexWriter writer = new IndexWriter(dir, config);
        FileChannel ch = FileChannel.open(vecPath, StandardOpenOption.READ)) {
      AtomicInteger next = new AtomicInteger();
      ExecutorService pool = Executors.newFixedThreadPool(threads);
      List<Future<?>> done = new ArrayList<>();
      for (int t = 0; t < threads; t++) {
        done.add(
            pool.submit(
                () -> {
                  ByteBuffer buf = ByteBuffer.allocate(4 * dim).order(ByteOrder.LITTLE_ENDIAN);
                  for (int r = next.getAndIncrement(); r < ids.size(); r = next.getAndIncrement()) {
                    buf.clear();
                    long pos = 4L * dim * r;
                    while (buf.hasRemaining()) {
                      if (ch.read(buf, pos + buf.position()) < 0) {
                        throw new IOException("vectors.f32 ends early");
                      }
                    }
                    buf.flip();
                    float[] v = new float[dim];
                    buf.asFloatBuffer().get(v);
                    Document d = new Document();
                    // DenseVectorDocumentGenerator's fields.
                    d.add(new StringField(Constants.ID, ids.get(r), Field.Store.YES));
                    d.add(new BinaryDocValuesField(Constants.ID, new BytesRef(ids.get(r))));
                    d.add(new KnnFloatVectorField(Constants.VECTOR, v, VectorSimilarityFunction.DOT_PRODUCT));
                    writer.addDocument(d);
                  }
                  return null;
                }));
      }
      try {
        for (Future<?> f : done) {
          f.get();
        }
      } finally {
        // Its threads would keep the JVM alive after a failed document.
        pool.shutdownNow();
      }
      added = System.nanoTime();
      writer.forceMerge(1);
      writer.commit();
    } finally {
      if (mergePool != null) {
        mergePool.shutdownNow();
      }
    }
    long end = System.nanoTime();
    double secs = (end - start) / 1e9;
    Map<String, Object> s = new LinkedHashMap<>();
    s.put("kind", kind);
    s.put("seed", seed);
    s.put("m", M);
    s.put("ef_construction", EF_CONSTRUCTION);
    s.put("threads", threads);
    s.put("merge_workers", mergeWorkers);
    s.put("rows", ids.size());
    s.put("dim", dim);
    s.put("build_s", secs);
    s.put("add_s", (added - start) / 1e9);
    s.put("merge_s", (end - added) / 1e9);
    s.putAll(jvm());
    writeJson(Path.of(out + ".json"), s);
  }

  // ---- index-bm25

  static void indexBm25(Map<String, String> a) throws Exception {
    Path data = Path.of(need(a, "data"));
    Path out = Path.of(need(a, "out"));
    // BeirFlatCollection reads every file of its input directory; a BEIR
    // dataset directory also holds the queries.
    Path input = Files.createTempDirectory("beir-corpus");
    Files.createSymbolicLink(input.resolve("corpus.jsonl"), data.resolve("corpus.jsonl").toAbsolutePath());
    long start = System.nanoTime();
    IndexCollection.main(
        new String[] {
          "-collection", "BeirFlatCollection",
          "-input", input.toString(),
          "-index", out.toString(),
          "-generator", "DefaultLuceneDocumentGenerator",
          "-threads", "1",
          "-storePositions", "-storeDocvectors", "-storeRaw"
        });
    double secs = (System.nanoTime() - start) / 1e9;
    Map<String, Object> s = new LinkedHashMap<>();
    s.put("build_s", secs);
    s.putAll(jvm());
    writeJson(Path.of(out + ".json"), s);
  }

  // ---- queries

  record Queries(List<String> ids, Map<String, float[]> vectors, Map<String, String> texts) {}

  // The queries of a faiss flat index directory ("index" and "docid"), in
  // the order of qids or by ID.
  static Queries vectorQueries(Path dir, String qidsFile) throws IOException {
    byte[] raw = Files.readAllBytes(dir.resolve("index"));
    ByteBuffer b = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
    if (raw.length < 45 || raw[0] != 'I' || raw[1] != 'x' || raw[2] != 'F' || raw[3] != 'I') {
      fail(dir + ": not a faiss IndexFlatIP");
    }
    int dim = b.getInt(4);
    long n = b.getLong(8);
    long count = b.getLong(37);
    if (count != n * dim || raw.length != 45 + 4 * count) {
      fail(dir + ": " + count + " values for " + n + " vectors of " + dim);
    }
    List<String> ids = Files.readAllLines(dir.resolve("docid"), StandardCharsets.UTF_8);
    ids.removeIf(String::isEmpty);
    if (ids.size() != n) {
      fail(dir + ": " + ids.size() + " IDs for " + n + " vectors");
    }
    Map<String, float[]> vecs = new HashMap<>();
    b.position(45);
    for (String id : ids) {
      float[] v = new float[dim];
      b.asFloatBuffer().get(v);
      b.position(b.position() + 4 * dim);
      vecs.put(id, v);
    }
    return new Queries(order(qidsFile, vecs.keySet()), vecs, null);
  }

  // The test queries of a BEIR dataset directory, as cmd/bm25 reads them:
  // queries.jsonl filtered by qrels/test.tsv.
  static Queries textQueries(Path data, String qidsFile) throws IOException {
    java.util.Set<String> test = new java.util.HashSet<>();
    for (String line : Files.readAllLines(data.resolve("qrels/test.tsv"), StandardCharsets.UTF_8)) {
      String[] f = line.split("\t");
      if (f.length >= 3 && !f[0].equals("query-id")) {
        test.add(f[0]);
      }
    }
    com.fasterxml.jackson.databind.ObjectMapper json = new com.fasterxml.jackson.databind.ObjectMapper();
    Map<String, String> texts = new HashMap<>();
    for (String line : Files.readAllLines(data.resolve("queries.jsonl"), StandardCharsets.UTF_8)) {
      if (line.isBlank()) {
        continue;
      }
      com.fasterxml.jackson.databind.JsonNode q = json.readTree(line);
      String id = q.get("_id").asText();
      if (test.contains(id)) {
        texts.put(id, q.get("text").asText());
      }
    }
    return new Queries(order(qidsFile, texts.keySet()), null, texts);
  }

  static List<String> order(String qidsFile, java.util.Set<String> have) throws IOException {
    if (qidsFile == null) {
      List<String> ids = new ArrayList<>(have);
      ids.sort(String::compareTo);
      return ids;
    }
    List<String> ids = new ArrayList<>();
    for (String l : Files.readAllLines(Path.of(qidsFile), StandardCharsets.UTF_8)) {
      if (!l.isBlank()) {
        if (!have.contains(l.strip())) {
          fail("query " + l.strip() + " of " + qidsFile + " is missing");
        }
        ids.add(l.strip());
      }
    }
    return ids;
  }

  // ---- search

  record Hit(String id, float score) {}

  interface Search {
    List<Hit> run(String qid) throws IOException;
  }

  static List<Hit> hits(IndexSearcher searcher, TopDocs top, String dropID) throws IOException {
    StoredFields stored = searcher.storedFields();
    List<Hit> out = new ArrayList<>(top.scoreDocs.length);
    for (ScoreDoc sd : top.scoreDocs) {
      String id = stored.document(sd.doc).get(Constants.ID);
      if (dropID != null && id.equals(dropID)) {
        continue;
      }
      out.add(new Hit(id, sd.score));
    }
    return out;
  }

  static void searchHnsw(Map<String, String> a) throws Exception {
    Queries qs = vectorQueries(Path.of(need(a, "queries")), a.get("qids"));
    int k = intFlag(a, "k", 10);
    try (DirectoryReader reader = DirectoryReader.open(FSDirectory.open(Path.of(need(a, "index"))))) {
      IndexSearcher searcher = new IndexSearcher(reader);
      Map<String, Search> byEf = new LinkedHashMap<>();
      for (String e : need(a, "ef").split(",")) {
        int ef = Integer.parseInt(e);
        if (ef < k) {
          fail("ef " + ef + " below k " + k);
        }
        byEf.put(
            "ef" + ef,
            qid -> {
              // HnswDenseSearcher.search: efSearch is the query's k.
              Query q = new KnnFloatVectorQuery(Constants.VECTOR, qs.vectors().get(qid), ef);
              return hits(searcher, searcher.search(q, k, BY_SCORE_THEN_ID, true), null);
            });
      }
      timed(a, qs.ids(), byEf, "lucene-hnsw", false);
    }
  }

  static void searchBm25(Map<String, String> a) throws Exception {
    Queries qs = textQueries(Path.of(need(a, "data")), a.get("qids"));
    int k = Integer.parseInt(need(a, "k"));
    Analyzer analyzer = DefaultEnglishAnalyzer.newDefaultInstance();
    try (DirectoryReader reader = DirectoryReader.open(FSDirectory.open(Path.of(need(a, "index"))))) {
      IndexSearcher searcher = new IndexSearcher(reader);
      searcher.setSimilarity(new BM25Similarity(0.9f, 0.4f));
      Map<String, Search> one = new LinkedHashMap<>();
      one.put(
          "k" + k,
          qid -> {
            Query q = new BagOfWordsQueryGenerator().buildQuery(Constants.CONTENTS, analyzer, qs.texts().get(qid));
            // The query's own document is left out when the run is written,
            // after Anserini's tie adjustment, as BaseSearcher orders them.
            return hits(searcher, searcher.search(q, k, BY_SCORE_THEN_ID, true), null);
          });
      timed(a, qs.ids(), one, "Anserini", true);
    }
  }

  static void timed(Map<String, String> a, List<String> qids, Map<String, Search> searches, String tag, boolean anserini)
      throws Exception {
    int passes = intFlag(a, "passes", 8);
    int discard = intFlag(a, "discard", 4);
    if (discard >= passes) {
      fail("--discard must leave at least one pass");
    }
    Path out = Path.of(need(a, "out"));
    Files.createDirectory(out);
    Map<String, Object> summary = new LinkedHashMap<>();
    summary.put("passes", passes);
    summary.put("discard", discard);
    summary.put("queries", qids.size());
    summary.put("affinity_start", affinity());
    Map<String, Object> per = new LinkedHashMap<>();
    for (Map.Entry<String, Search> e : searches.entrySet()) {
      long[][] ns = new long[passes][qids.size()];
      List<List<Hit>> last = new ArrayList<>();
      for (int p = 0; p < passes; p++) {
        last.clear();
        for (int j = 0; j < qids.size(); j++) {
          long t0 = System.nanoTime();
          List<Hit> h = e.getValue().run(qids.get(j));
          ns[p][j] = System.nanoTime() - t0;
          last.add(h);
        }
      }
      try (BufferedWriter w = Files.newBufferedWriter(out.resolve(e.getKey() + ".run"))) {
        for (int j = 0; j < qids.size(); j++) {
          writeRun(w, qids.get(j), last.get(j), tag + "-" + e.getKey(), false, anserini ? qids.get(j) : null);
        }
      }
      if (anserini) {
        try (BufferedWriter w = Files.newBufferedWriter(out.resolve(e.getKey() + ".anserini.run"))) {
          for (int j = 0; j < qids.size(); j++) {
            writeRun(w, qids.get(j), last.get(j), tag, true, qids.get(j));
          }
        }
      }
      String config = a.getOrDefault("config", "lucene-" + e.getKey());
      long seed = Long.parseLong(a.getOrDefault("seed", "0"));
      try (BufferedWriter w = Files.newBufferedWriter(out.resolve(e.getKey() + ".jsonl"))) {
        com.fasterxml.jackson.databind.ObjectMapper json = new com.fasterxml.jackson.databind.ObjectMapper();
        int first = Math.max(discard - 1, 0);
        for (int p = first; p < passes; p++) {
          for (int j = 0; j < qids.size(); j++) {
            Map<String, Object> r = new LinkedHashMap<>();
            r.put("config", config);
            r.put("seed", seed);
            r.put("pass", p - first);
            r.put("query", qids.get(j));
            r.put("total_ns", ns[p][j]);
            r.put("encode_ns", 0);
            r.put("bm25_ns", 0);
            r.put("dense_ns", 0);
            r.put("fuse_ns", 0);
            w.write(json.writeValueAsString(r) + "\n");
          }
        }
      }
      List<Double> means = new ArrayList<>();
      try (BufferedWriter w = Files.newBufferedWriter(out.resolve(e.getKey() + ".times.tsv"))) {
        w.write("qid\tpass\tns\n");
        for (int p = discard; p < passes; p++) {
          long sum = 0;
          for (int j = 0; j < qids.size(); j++) {
            w.write(qids.get(j) + "\t" + (p - discard + 1) + "\t" + ns[p][j] + "\n");
            sum += ns[p][j];
          }
          means.add(sum / 1e6 / qids.size());
        }
      }
      per.put(e.getKey(), Map.of("mean_ms_per_pass", means));
    }
    summary.put("searches", per);
    summary.put("affinity_end", affinity());
    summary.putAll(jvm());
    writeJson(out.resolve("summary.json"), summary);
  }

  // writeRun writes a query's hits, leaving out the document dropID (BM25's
  // -removeQuery); with anserini, the scores as SearchCollection writes them:
  // ScoreTiesAdjusterReranker over all the hits, before the query's own
  // document is left out (BaseSearcher.processScoredDocs), each score rounded
  // to four decimals and lowered by 1e-6 per tie before it, a tie being a
  // score not more than 1e-4 below the one before as already lowered, printed
  // with %f (Anserini 2.3.0, rerank/lib/ScoreTiesAdjusterReranker.java).
  static void writeRun(BufferedWriter w, String qid, List<Hit> hits, String tag, boolean anserini, String dropID)
      throws IOException {
    float[] adj = new float[hits.size()];
    int dup = 0;
    for (int i = 0; i < hits.size(); i++) {
      adj[i] = (float) (Math.round(hits.get(i).score() * 1e4d) / 1e4d);
      if (i == 0 || adj[i - 1] - adj[i] > 1e-4f) {
        dup = 0;
      } else {
        dup++;
        adj[i] -= 1e-6f * dup;
      }
    }
    int rank = 0;
    for (int i = 0; i < hits.size(); i++) {
      Hit h = hits.get(i);
      if (dropID != null && h.id().equals(dropID)) {
        continue;
      }
      String score = anserini ? String.format(Locale.ROOT, "%f", adj[i]) : Float.toString(h.score());
      w.write(qid + " Q0 " + h.id() + " " + (++rank) + " " + score + " " + tag + "\n");
    }
  }

  // ---- exact

  static void exact(Map<String, String> a) throws Exception {
    Queries qs = vectorQueries(Path.of(need(a, "queries")), a.get("qids"));
    int k = intFlag(a, "k", 10);
    try (DirectoryReader reader = DirectoryReader.open(FSDirectory.open(Path.of(need(a, "index"))));
        BufferedWriter w = Files.newBufferedWriter(Path.of(need(a, "run")))) {
      for (String qid : qs.ids()) {
        float[] q = qs.vectors().get(qid);
        PriorityQueue<Hit> top =
            new PriorityQueue<>((x, y) -> x.score() != y.score() ? Float.compare(x.score(), y.score()) : y.id().compareTo(x.id()));
        for (LeafReaderContext leaf : reader.leaves()) {
          FieldInfo fi = leaf.reader().getFieldInfos().fieldInfo(Constants.VECTOR);
          FloatVectorValues values = leaf.reader().getFloatVectorValues(Constants.VECTOR);
          StoredFields stored = leaf.reader().storedFields();
          KnnVectorValues.DocIndexIterator it = values.iterator();
          for (int doc = it.nextDoc(); doc != DocIdSetIterator.NO_MORE_DOCS; doc = it.nextDoc()) {
            float s = fi.getVectorSimilarityFunction().compare(q, values.vectorValue(it.index()));
            if (top.size() < k || s > top.peek().score()) {
              top.add(new Hit(stored.document(doc).get(Constants.ID), s));
              if (top.size() > k) {
                top.poll();
              }
            } else if (s == top.peek().score()) {
              String id = stored.document(doc).get(Constants.ID);
              if (id.compareTo(top.peek().id()) < 0) {
                top.poll();
                top.add(new Hit(id, s));
              }
            }
          }
        }
        List<Hit> hs = new ArrayList<>(top);
        hs.sort((x, y) -> x.score() != y.score() ? Float.compare(y.score(), x.score()) : x.id().compareTo(y.id()));
        writeRun(w, qid, hs, "lucene-exact", false, null);
      }
    }
  }

  // ---- environment

  static Map<String, Object> jvm() throws IOException {
    Map<String, Object> m = new LinkedHashMap<>();
    m.put("lucene", Version.LATEST.toString());
    m.put("java", System.getProperty("java.vm.name") + " " + System.getProperty("java.runtime.version"));
    m.put("jvm_args", ManagementFactory.getRuntimeMXBean().getInputArguments());
    m.put("available_processors", Runtime.getRuntime().availableProcessors());
    m.put("heap_max_bytes", Runtime.getRuntime().maxMemory());
    List<String> gcs = new ArrayList<>();
    ManagementFactory.getGarbageCollectorMXBeans().forEach(g -> gcs.add(g.getName()));
    m.put("collectors", gcs);
    long peakHeap = 0;
    for (MemoryPoolMXBean p : ManagementFactory.getMemoryPoolMXBeans()) {
      if (p.getType() == MemoryType.HEAP && p.getPeakUsage() != null) {
        peakHeap += p.getPeakUsage().getUsed();
      }
    }
    m.put("heap_peak_bytes_summed_over_pools", peakHeap);
    m.put("vm_hwm_kib", status("VmHWM"));
    m.put("rand_seed", HnswGraphBuilder.randSeed);
    return m;
  }

  static Map<String, Object> affinity() throws IOException {
    Map<String, Object> m = new TreeMap<>();
    m.put("cpus_allowed_list", status("Cpus_allowed_list"));
    m.put("available_processors", Runtime.getRuntime().availableProcessors());
    return m;
  }

  static String status(String key) throws IOException {
    for (String line : Files.readAllLines(Path.of("/proc/self/status"))) {
      if (line.startsWith(key + ":")) {
        return line.substring(key.length() + 1).strip();
      }
    }
    return "";
  }

  static void writeJson(Path p, Map<String, Object> m) throws IOException {
    Files.writeString(
        p,
        new com.fasterxml.jackson.databind.ObjectMapper()
                .writerWithDefaultPrettyPrinter()
                .writeValueAsString(m)
            + "\n");
  }
}
