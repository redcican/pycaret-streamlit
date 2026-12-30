import Foundation

/// Where every cell of a delimited file starts and ends. Numbers are read straight from the bytes,
/// because a text object for each cell made large files slow to open and took several times their size in memory.
struct Fields {
    private let bytes: [UInt8]
    private var starts = [UInt32](), ends = [UInt32]()
    private var rows = [Int]()              // the first cell of each row, and one past the last cell at the end
    private var odd = [Int: String]()       // cells whose text is not simply a part of the file, such as "a ""b"""

    init(_ b: [UInt8], _ delim: UInt8) throws {
        guard b.count < Int(UInt32.max) else { throw EidoError("Files of 4 GB or more cannot be opened.") }
        bytes = b
        let n = b.count, quote = UInt8(ascii: "\"")
        var s = [UInt32](), e = [UInt32](), r = [0], strange = [Int: String]()
        s.reserveCapacity(n / 5); e.reserveCapacity(n / 5)
        b.withUnsafeBufferPointer { p in
            var i = 0, begin = 0
            func endRow() {
                // A line without anything in it is not a row.
                let first = r[r.count - 1]
                if s.count == first + 1, s[first] == e[first], strange[first] == nil { s.removeLast(); e.removeLast() } else { r.append(s.count) }
            }
            var open = false        // something of the current row has been seen
            while i < n {
                let c = p[i]
                if c == quote && i == begin {
                    var j = i + 1, plain = true
                    while j < n { if p[j] == quote { if j + 1 < n && p[j + 1] == quote { plain = false; j += 2; continue }; break }; j += 1 }
                    let stop = j
                    if j < n { j += 1 }
                    if j < n && p[j] != delim && p[j] != 10 && p[j] != 13 { plain = false }
                    if plain { s.append(UInt32(i + 1)); e.append(UInt32(stop)); i = j }
                    else {
                        var text = [UInt8](), inside = true, k = i + 1
                        while k < n {
                            let d = p[k]
                            if inside { if d == quote { if k + 1 < n && p[k + 1] == quote { text.append(quote); k += 1 } else { inside = false } } else { text.append(d) } }
                            else if d == quote && text.isEmpty { inside = true }
                            else if d == delim || d == 10 || d == 13 { break }
                            else { text.append(d) }
                            k += 1
                        }
                        strange[s.count] = String(decoding: text, as: UTF8.self)
                        s.append(UInt32(i)); e.append(UInt32(k)); i = k
                    }
                } else {
                    while i < n && p[i] != delim && p[i] != 10 && p[i] != 13 { i += 1 }
                    s.append(UInt32(begin)); e.append(UInt32(i))
                }
                // Now at a separator, a line break or the end.
                open = false
                if i < n {
                    if p[i] == delim { open = true } else { endRow(); if p[i] == 13 && i + 1 < n && p[i + 1] == 10 { i += 1 } }
                    i += 1
                } else { endRow() }
                begin = i
            }
            if open { s.append(UInt32(n)); e.append(UInt32(n)); endRow() }      // the file ends with a separator
        }
        starts = s; ends = e; rows = r; odd = strange
    }

    private func text(_ k: Int) -> String {
        if let t = odd[k] { return t.trimmingCharacters(in: .whitespaces) }
        var a = Int(starts[k]), b = Int(ends[k])
        while a < b, bytes[a] == 32 || bytes[a] == 9 { a += 1 }
        while b > a, bytes[b - 1] == 32 || bytes[b - 1] == 9 { b -= 1 }
        let s = String(decoding: bytes[a..<b], as: UTF8.self)
        // Rarer kinds of spaces take more than one byte.
        return a < b && (bytes[a] >= 128 || bytes[b - 1] >= 128) ? s.trimmingCharacters(in: .whitespaces) : s
    }
    /// The cell as a number, NaN when it is empty or marked as missing, and nil when it is something else.
    private func number(_ k: Int, _ p: UnsafeBufferPointer<UInt8>, _ comma: Bool) -> Double? {
        if odd.isEmpty || odd[k] == nil {
            var a = Int(starts[k]), b = Int(ends[k])
            while a < b, p[a] == 32 || p[a] == 9 { a += 1 }
            while b > a, p[b - 1] == 32 || p[b - 1] == 9 { b -= 1 }
            if a == b { return .nan }
            // Up to 15 digits and a power of ten below 1e22 are exact, so one division rounds correctly.
            var i = a, m: UInt64 = 0, digits = 0, after = 0, point = false
            let minus = p[i] == 45
            if minus || p[i] == 43 { i += 1 }
            var simple = i < b
            while i < b {
                let c = p[i]
                if c >= 48 && c <= 57 { m = m * 10 + UInt64(c - 48); if m > 0 { digits += 1 }; if point { after += 1 }; if digits > 15 || after > 22 { simple = false; break } }
                else if !point && (c == 46 || (comma && c == 44)) { point = true }
                else { simple = false; break }
                i += 1
            }
            if simple && p[b - 1] >= 48 && p[b - 1] <= 57 {
                let v = Double(m) / Fields.tens[after]
                return minus ? -v : v
            }
        }
        let s = text(k)
        if Table.missingMarks.contains(s) { return .nan }
        guard let v = Double(s) ?? (comma ? Double(s.replacingOccurrences(of: ",", with: ".")) : nil) else { return nil }
        return v.isFinite ? v : .nan
    }
    private static let tens: [Double] = (0...22).map { Double("1e\($0)")! }

    func table(decimalComma: Bool) throws -> Table {
        let n = rows.count - 2
        guard n > 0 else { throw EidoError("The file needs a header row and at least one row of data.") }
        let names = Table.unique((rows[0]..<rows[1]).map(text)), block = 16_384, blocks = (n + block - 1) / block
        func cell(_ i: Int, _ j: Int) -> Int? { let k = rows[i + 1] + j; return k < rows[i + 2] ? k : nil }
        func span(_ q: Int) -> Range<Int> { (q * block)..<min(n, (q + 1) * block) }
        // Columns one after another, with the rows of each shared between the cores.
        let columns = names.enumerated().map { j, name -> Column in
            // The first rows usually show that a column holds text.
            let numeric = (0..<min(n, 100)).allSatisfy { i in cell(i, j).map { k in bytes.withUnsafeBufferPointer { number(k, $0, decimalComma) } != nil } ?? true }
            if numeric {
                let parts = parallelMap(blocks) { q -> [Double]? in
                    bytes.withUnsafeBufferPointer { p in
                        var out = [Double]()
                        out.reserveCapacity(block)
                        for i in span(q) {
                            guard let k = cell(i, j) else { out.append(.nan); continue }
                            guard let v = number(k, p, decimalComma) else { return nil }
                            out.append(v)
                        }
                        return out
                    }
                }
                if !parts.contains(where: { $0 == nil }) { return Column(name: name, values: .numeric(parts.flatMap { $0! })) }
            }
            return Column(name: name, values: .text(parallelMap(blocks) { q in
                span(q).map { i -> String? in
                    guard let k = cell(i, j) else { return nil }
                    let s = text(k)
                    return Table.missingMarks.contains(s) ? nil : s
                }
            }.flatMap { $0 }))
        }
        return Table(columns: columns)
    }
}
