import Foundation
#if canImport(FoundationXML)
import FoundationXML
#endif
#if canImport(Compression)
import Compression
#endif

public struct Column: Sendable, Identifiable, Equatable {
    public enum Values: Sendable, Equatable {   // NaN and nil are missing
        case numeric([Double]); case text([String?])
        /// Missing equals missing, so a table with gaps still equals its own copy.
        public static func == (a: Values, b: Values) -> Bool {
            switch (a, b) {
            case (.numeric(let x), .numeric(let y)): return x.count == y.count && zip(x, y).allSatisfy { $0 == $1 || ($0.isNaN && $1.isNaN) }
            case (.text(let x), .text(let y)): return x == y
            default: return false
            }
        }
    }
    public var name: String
    public var values: Values
    public var id: String { name }
    public init(name: String, values: Values) { self.name = name; self.values = values }
    public var count: Int { switch values { case .numeric(let v): return v.count; case .text(let v): return v.count } }
    public var isNumeric: Bool { if case .numeric = values { return true }; return false }
    public var numbers: [Double] {
        switch values { case .numeric(let v): return v; case .text(let v): return v.map { $0.flatMap(Double.init) ?? .nan } }
    }
    public var strings: [String?] {
        switch values { case .numeric(let v): return v.map { $0.isNaN ? nil : Column.format($0) }; case .text(let v): return v }
    }
    public func string(_ i: Int) -> String? {
        switch values { case .numeric(let v): return v[i].isNaN ? nil : Column.format(v[i]); case .text(let v): return v[i] }
    }
    public var missing: Int { switch values { case .numeric(let v): return v.reduce(0) { $0 + ($1.isNaN ? 1 : 0) }; case .text(let v): return v.reduce(0) { $0 + ($1 == nil ? 1 : 0) } } }
    public func select(_ idx: [Int]) -> Column {
        switch values {
        case .numeric(let v): return Column(name: name, values: .numeric(idx.map { v[$0] }))
        case .text(let v): return Column(name: name, values: .text(idx.map { v[$0] }))
        }
    }
    public static func format(_ v: Double) -> String { v == v.rounded() && abs(v) < 1e15 ? String(Int64(v)) : String(v) }
}

public struct Table: Sendable, Equatable {
    public var columns: [Column]
    public init(columns: [Column] = []) { self.columns = columns }
    public var rowCount: Int { columns.first?.count ?? 0 }
    public var names: [String] { columns.map(\.name) }
    public subscript(_ name: String) -> Column? { columns.first { $0.name == name } }
    public func select(rows: [Int]) -> Table { Table(columns: columns.map { $0.select(rows) }) }
    public func dropping(_ names: Set<String>) -> Table { Table(columns: columns.filter { !names.contains($0.name) }) }

    // MARK: Reading

    public static func load(_ url: URL) throws -> Table {
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        switch url.pathExtension.lowercased() {
        case "xlsx": return try fromRows(XLSX.read(data))
        case "tsv": return try parse(data, delimiter: UInt8(ascii: "\t"))
        default: return try parse(data)
        }
    }

    public static func parse(_ data: Data, delimiter: UInt8? = nil) throws -> Table {
        var bytes = [UInt8](data)
        if bytes.starts(with: [0xEF, 0xBB, 0xBF]) { bytes.removeFirst(3) }
        if String(bytes: bytes, encoding: .utf8) == nil {
            // Old Excel exports are usually Windows-1252.
            guard let s = String(bytes: bytes, encoding: .windowsCP1252) else { throw EidoError("This file is not text in a supported encoding.") }
            bytes = Array(s.utf8)
        }
        // Separators are counted in the header only, outside quotes. A quoted name may contain them, and line breaks too.
        var seen = [UInt8: Int](), inside = false
        for c in bytes {
            if c == UInt8(ascii: "\"") { inside.toggle() } else if !inside { if c == 10 || c == 13 { break }; seen[c, default: 0] += 1 }
        }
        let delim = delimiter ?? [UInt8(ascii: ","), UInt8(ascii: ";"), UInt8(ascii: "\t")].max { seen[$0, default: 0] < seen[$1, default: 0] }!
        var rows = [[String]](), row = [String](), field = [UInt8](), quoted = false, i = 0
        let q = UInt8(ascii: "\"")
        func endField() { row.append(String(decoding: field, as: UTF8.self)); field.removeAll(keepingCapacity: true) }
        func endRow() { endField(); if !(row.count == 1 && row[0].isEmpty) { rows.append(row) }; row = [] }
        while i < bytes.count {
            let c = bytes[i]
            if quoted {
                if c == q { if i + 1 < bytes.count && bytes[i + 1] == q { field.append(q); i += 1 } else { quoted = false } } else { field.append(c) }
            } else if c == q && field.isEmpty { quoted = true }
            else if c == delim { endField() }
            else if c == 10 { endRow() }
            else if c == 13 { if i + 1 >= bytes.count || bytes[i + 1] != 10 { endRow() } }
            else { field.append(c) }
            i += 1
        }
        if !field.isEmpty || !row.isEmpty { endRow() }
        return try fromRows(rows, decimalComma: delim == UInt8(ascii: ";"))
    }

    static let missingMarks: Set<String> = ["", "NA", "N/A", "NaN", "nan", "null", "NULL", "None", "#N/A", "-nan", "<NA>"]

    public static func fromRows(_ rows: [[String]], decimalComma: Bool = false) throws -> Table {
        guard let header = rows.first, rows.count > 1 else { throw EidoError("The file needs a header row and at least one row of data.") }
        let width = header.count
        var used = Set<String>()
        let names = (0..<width).map { j -> String in
            let base = header[j].trimmingCharacters(in: .whitespaces)
            var name = base.isEmpty ? "Column \(j + 1)" : base, k = 1
            while used.contains(name) { name = "\(base).\(k)"; k += 1 }
            used.insert(name)
            return name
        }
        let columns = parallelMap(width) { j -> Column in
            var nums = [Double](), ok = true
            nums.reserveCapacity(rows.count - 1)
            for r in rows.dropFirst() {
                let s = j < r.count ? r[j].trimmingCharacters(in: .whitespaces) : ""
                if missingMarks.contains(s) { nums.append(.nan) }
                else if let v = Double(s) ?? (decimalComma ? Double(s.replacingOccurrences(of: ",", with: ".")) : nil) { nums.append(v.isFinite ? v : .nan) }
                else { ok = false; break }
            }
            if ok { return Column(name: names[j], values: .numeric(nums)) }
            return Column(name: names[j], values: .text(rows.dropFirst().map { r in
                let s = j < r.count ? r[j].trimmingCharacters(in: .whitespaces) : ""
                return missingMarks.contains(s) ? nil : s
            }))
        }
        return Table(columns: columns)
    }

    // MARK: Writing

    public func csv() -> Data {
        func esc(_ s: String) -> String { s.contains { ",\"\n\r".contains($0) } ? "\"" + s.replacingOccurrences(of: "\"", with: "\"\"") + "\"" : s }
        var out = names.map(esc).joined(separator: ",") + "\n"
        for i in 0..<rowCount { out += columns.map { esc($0.string(i) ?? "") }.joined(separator: ",") + "\n" }
        return Data(out.utf8)
    }
    public func write(to url: URL) throws {
        try (url.pathExtension.lowercased() == "xlsx" ? XLSX.write(self) : csv()).write(to: url, options: .atomic)
    }
}

/// Minimal reader and writer for the first sheet of an Excel workbook.
enum XLSX {
    static func read(_ data: Data) throws -> [[String]] {
        let zip = try Zip(data)
        let shared = try zip.entry("xl/sharedStrings.xml").map { SharedStrings.parse($0) } ?? []
        // Follow the workbook's own order, because sheet1.xml is not always the first tab.
        var path = "xl/worksheets/sheet1.xml"
        if let wb = try zip.entry("xl/workbook.xml"), let rels = try zip.entry("xl/_rels/workbook.xml.rels") {
            let sheets = Attributes.collect(wb, element: "sheet"), links = Attributes.collect(rels, element: "Relationship")
            if let id = sheets.first?["r:id"], let t = links.first(where: { $0["Id"] == id })?["Target"] { path = t.hasPrefix("/") ? String(t.dropFirst()) : "xl/" + t }
        }
        guard let sheet = try zip.entry(path) else { throw EidoError("The workbook has no readable sheet.") }
        return Sheet.parse(sheet, shared)
    }

    private final class Attributes: NSObject, XMLParserDelegate {
        let element: String; var found = [[String: String]]()
        init(_ e: String) { element = e }
        static func collect(_ d: Data, element: String) -> [[String: String]] { let a = Attributes(element); let p = XMLParser(data: d); p.delegate = a; p.parse(); return a.found }
        func parser(_ parser: XMLParser, didStartElement e: String, namespaceURI: String?, qualifiedName: String?, attributes: [String: String] = [:]) { if e == element { found.append(attributes) } }
    }
    private final class SharedStrings: NSObject, XMLParserDelegate {
        var out = [String](), text = "", inText = false, phonetic = false
        static func parse(_ d: Data) -> [String] { let s = SharedStrings(); let p = XMLParser(data: d); p.delegate = s; p.parse(); return s.out }
        func parser(_ parser: XMLParser, didStartElement e: String, namespaceURI: String?, qualifiedName: String?, attributes: [String: String] = [:]) {
            if e == "si" { text = "" } else if e == "rPh" { phonetic = true } else if e == "t" { inText = !phonetic }
        }
        func parser(_ parser: XMLParser, foundCharacters s: String) { if inText { text += s } }
        func parser(_ parser: XMLParser, didEndElement e: String, namespaceURI: String?, qualifiedName: String?) {
            if e == "si" { out.append(text) } else if e == "rPh" { phonetic = false } else if e == "t" { inText = false }
        }
    }
    private final class Sheet: NSObject, XMLParserDelegate {
        let shared: [String]
        var rows = [[String]](), row = [String](), text = "", type = "", column = 0, reading = false
        init(_ s: [String]) { shared = s }
        static func parse(_ d: Data, _ shared: [String]) -> [[String]] { let s = Sheet(shared); let p = XMLParser(data: d); p.delegate = s; p.parse(); return s.rows }
        func parser(_ parser: XMLParser, didStartElement e: String, namespaceURI: String?, qualifiedName: String?, attributes a: [String: String] = [:]) {
            switch e {
            case "row": row = []
            case "c":
                type = a["t"] ?? ""; text = ""; column = row.count
                if let r = a["r"] {
                    var c = 0
                    for u in r.unicodeScalars where u.value >= 65 && u.value <= 90 { c = c * 26 + Int(u.value) - 64 }
                    if c > 0 { column = c - 1 }
                }
            case "v", "t": reading = true
            default: break
            }
        }
        func parser(_ parser: XMLParser, foundCharacters s: String) { if reading { text += s } }
        func parser(_ parser: XMLParser, didEndElement e: String, namespaceURI: String?, qualifiedName: String?) {
            switch e {
            case "v", "t": reading = false
            case "c":
                while row.count < column { row.append("") }
                let v = type == "s" ? (Int(text).flatMap { shared.indices.contains($0) ? shared[$0] : nil } ?? "") : (type == "e" ? "" : text)
                if row.count == column { row.append(v) } else { row[column] = v }
            case "row": if row.contains(where: { !$0.isEmpty }) { rows.append(row) }
            default: break
            }
        }
    }

    static func write(_ t: Table) -> Data {
        func esc(_ s: String) -> String { s.replacingOccurrences(of: "&", with: "&amp;").replacingOccurrences(of: "<", with: "&lt;").replacingOccurrences(of: ">", with: "&gt;") }
        func text(_ s: String) -> String { "<c t=\"inlineStr\"><is><t xml:space=\"preserve\">\(esc(s))</t></is></c>" }
        var sheet = "<?xml version=\"1.0\" encoding=\"UTF-8\"?><worksheet xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\"><sheetData><row>"
        sheet += t.names.map(text).joined() + "</row>"
        for i in 0..<t.rowCount {
            sheet += "<row>"
            for c in t.columns { sheet += c.string(i).map { c.isNumeric ? "<c><v>\($0)</v></c>" : text($0) } ?? "<c/>" }
            sheet += "</row>"
        }
        sheet += "</sheetData></worksheet>"
        let x = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>", rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships", pkg = "http://schemas.openxmlformats.org/package/2006"
        let ct = "application/vnd.openxmlformats-officedocument.spreadsheetml"
        return Zip.stored([
            ("[Content_Types].xml", "\(x)<Types xmlns=\"\(pkg)/content-types\"><Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/><Default Extension=\"xml\" ContentType=\"application/xml\"/><Override PartName=\"/xl/workbook.xml\" ContentType=\"\(ct).sheet.main+xml\"/><Override PartName=\"/xl/worksheets/sheet1.xml\" ContentType=\"\(ct).worksheet+xml\"/></Types>"),
            ("_rels/.rels", "\(x)<Relationships xmlns=\"\(pkg)/relationships\"><Relationship Id=\"rId1\" Type=\"\(rel)/officeDocument\" Target=\"xl/workbook.xml\"/></Relationships>"),
            ("xl/workbook.xml", "\(x)<workbook xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\" xmlns:r=\"\(rel)\"><sheets><sheet name=\"Sheet1\" sheetId=\"1\" r:id=\"rId1\"/></sheets></workbook>"),
            ("xl/_rels/workbook.xml.rels", "\(x)<Relationships xmlns=\"\(pkg)/relationships\"><Relationship Id=\"rId1\" Type=\"\(rel)/worksheet\" Target=\"worksheets/sheet1.xml\"/></Relationships>"),
            ("xl/worksheets/sheet1.xml", sheet),
        ])
    }
}

struct Zip {
    private let bytes: [UInt8]
    private var index: [String: (method: Int, packed: Int, size: Int, offset: Int)] = [:]
    private func u16(_ i: Int) -> Int { Int(bytes[i]) | Int(bytes[i + 1]) << 8 }
    private func u32(_ i: Int) -> Int { u16(i) | u16(i + 2) << 16 }

    init(_ data: Data) throws {
        bytes = [UInt8](data)
        let bad = EidoError("This is not a valid Excel workbook. Old .xls files need to be saved as .xlsx first.")
        guard bytes.count > 22 else { throw bad }
        var e = bytes.count - 22
        while e >= 0 && u32(e) != 0x06054b50 { e -= 1 }
        guard e >= 0 else { throw bad }
        var p = u32(e + 16)
        for _ in 0..<u16(e + 10) {
            guard p + 46 <= bytes.count, u32(p) == 0x02014b50 else { throw bad }
            let n = u16(p + 28)
            guard p + 46 + n <= bytes.count else { throw bad }
            index[String(decoding: bytes[(p + 46)..<(p + 46 + n)], as: UTF8.self)] = (u16(p + 10), u32(p + 20), u32(p + 24), u32(p + 42))
            p += 46 + n + u16(p + 30) + u16(p + 32)
        }
    }
    func entry(_ name: String) throws -> Data? {
        guard let e = index[name] else { return nil }
        let bad = EidoError("The workbook is damaged.")
        guard e.offset + 30 <= bytes.count else { throw bad }
        let start = e.offset + 30 + u16(e.offset + 26) + u16(e.offset + 28)
        guard start + e.packed <= bytes.count, e.size < 1 << 31 else { throw bad }
        if e.method == 0 { return Data(bytes[start..<(start + e.packed)]) }
        guard e.method == 8 else { throw bad }
        #if canImport(Compression)
        var out = [UInt8](repeating: 0, count: max(1, e.size))
        let n = bytes.withUnsafeBufferPointer { compression_decode_buffer(&out, out.count, $0.baseAddress! + start, e.packed, nil, COMPRESSION_ZLIB) }
        guard n == e.size else { throw bad }
        return Data(out.prefix(n))
        #else
        throw EidoError("Reading compressed workbooks needs macOS.")
        #endif
    }
    static func stored(_ files: [(String, String)]) -> Data {
        let table = (0..<256).map { i -> UInt32 in (0..<8).reduce(UInt32(i)) { c, _ in c & 1 == 1 ? 0xEDB88320 ^ (c >> 1) : c >> 1 } }
        var out = [UInt8](), dir = [UInt8]()
        func le(_ v: Int, _ n: Int) -> [UInt8] { (0..<n).map { UInt8((v >> (8 * $0)) & 255) } }
        for (name, body) in files {
            let b = Array(body.utf8), nm = Array(name.utf8)
            let crc = Int(b.reduce(UInt32.max) { table[Int(($0 ^ UInt32($1)) & 255)] ^ ($0 >> 8) } ^ UInt32.max)
            let meta = le(20, 2) + le(0, 2) + le(0, 2) + le(0, 2) + le(0x21, 2) + le(crc, 4) + le(b.count, 4) + le(b.count, 4) + le(nm.count, 2) + le(0, 2)
            dir += le(0x02014b50, 4) + le(20, 2) + meta + le(0, 2) + le(0, 2) + le(0, 2) + le(0, 4) + le(out.count, 4) + nm
            out += le(0x04034b50, 4) + meta + nm + b
        }
        let at = out.count
        return Data(out + dir + le(0x06054b50, 4) + le(0, 4) + le(files.count, 2) + le(files.count, 2) + le(dir.count, 4) + le(at, 4) + le(0, 2))
    }
}
