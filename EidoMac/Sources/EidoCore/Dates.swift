import Foundation

/// Reads dates written as text, such as 2024-03-31 14:00, 31.03.2024 or 3/31/2024 2:00 PM.
public enum Dates {
    public enum Style: String, Codable, Sendable, CaseIterable { case yearFirst, monthFirst, dayFirst }
    /// What a model can learn from a date. A running count of days is left out on purpose: trees would use it to look up
    /// the neighbouring rows, which makes scores look better than they will be on later dates.
    public enum Part: String, Codable, Sendable, CaseIterable { case year = "year", month = "month", day = "day", weekday = "weekday", hour = "hour" }
    public struct Stamp: Sendable, Equatable {
        public let year: Int, month: Int, day: Int, hour: Int, minute: Int, second: Int
        /// Days since 1 January 1970, with the time of day as a fraction.
        public var days: Double { Double(Dates.dayNumber(year, month, day)) + (Double(hour) + Double(minute) / 60 + Double(second) / 3600) / 24 }
        /// 1 is Monday and 7 is Sunday.
        public var weekday: Int { let d = (Dates.dayNumber(year, month, day) + 3) % 7; return (d < 0 ? d + 7 : d) + 1 }
        func value(_ p: Part) -> Double {
            switch p {
            case .year: return Double(year)
            case .month: return Double(month)
            case .day: return Double(day)
            case .weekday: return Double(weekday)
            case .hour: return Double(hour) + Double(minute) / 60
            }
        }
    }
    static func dayNumber(_ year: Int, _ month: Int, _ day: Int) -> Int {
        let y = month <= 2 ? year - 1 : year, era = (y >= 0 ? y : y - 399) / 400, yoe = y - era * 400
        let doy = (153 * (month + (month > 2 ? -3 : 9)) + 2) / 5 + day - 1
        return era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468
    }
    private static func length(_ month: Int, _ year: Int) -> Int {
        switch month {
        case 2: return (year % 4 == 0 && year % 100 != 0) || year % 400 == 0 ? 29 : 28
        case 4, 6, 9, 11: return 30
        default: return 31
        }
    }

    public static func parse(_ s: String, _ style: Style) -> Stamp? {
        s.utf8.withContiguousStorageIfAvailable { read($0, style) } ?? Array(s.utf8).withUnsafeBufferPointer { read($0, style) }
    }
    private static func read(_ b: UnsafeBufferPointer<UInt8>, _ style: Style) -> Stamp? {
        var i = 0
        let n = b.count
        guard n >= 8, n <= 40 else { return nil }
        func number(_ most: Int) -> (value: Int, digits: Int)? {
            var v = 0, k = 0
            while i < n, k < most, b[i] >= 48, b[i] <= 57 { v = v * 10 + Int(b[i] - 48); i += 1; k += 1 }
            return k == 0 ? nil : (v, k)
        }
        guard let a = number(4), i < n else { return nil }
        let mark = b[i]
        guard mark == 45 || mark == 47 || mark == 46 else { return nil }     // - / .
        i += 1
        guard let m = number(2), i < n, b[i] == mark else { return nil }
        i += 1
        guard let c = number(4) else { return nil }
        let date: (Int, Int, Int)
        switch style {
        case .yearFirst: guard a.digits == 4, c.digits <= 2 else { return nil }; date = (a.value, m.value, c.value)
        case .monthFirst: guard a.digits <= 2, c.digits == 4 else { return nil }; date = (c.value, a.value, m.value)
        case .dayFirst: guard a.digits <= 2, c.digits == 4 else { return nil }; date = (c.value, m.value, a.value)
        }
        let (year, month, day) = date
        guard (1...12).contains(month), day >= 1, day <= length(month, year) else { return nil }
        var hour = 0, minute = 0, second = 0
        if i < n {
            guard b[i] == 32 || b[i] == 84 || b[i] == 44 else { return nil }     // space, T or comma
            while i < n, b[i] == 32 || b[i] == 84 || b[i] == 44 { i += 1 }
            guard let h = number(2), i < n, b[i] == 58 else { return nil }
            i += 1
            guard let q = number(2) else { return nil }
            hour = h.value; minute = q.value
            if i < n, b[i] == 58 {
                i += 1
                guard let s = number(2) else { return nil }
                second = min(59, s.value)
                if i < n, b[i] == 46 { i += 1; while i < n, b[i] >= 48, b[i] <= 57 { i += 1 } }
            }
            while i < n, b[i] == 32 { i += 1 }
            if i + 1 < n, b[i + 1] | 32 == 109, b[i] | 32 == 97 || b[i] | 32 == 112 {     // am or pm
                guard (1...12).contains(hour) else { return nil }
                hour = hour % 12 + (b[i] | 32 == 112 ? 12 : 0); i += 2
            }
            // A time zone is accepted but not used, because the local hour is what repeats from day to day.
            if i < n, b[i] | 32 == 122 { i += 1 }
            else if i < n, b[i] == 43 || b[i] == 45 { i += 1; while i < n, b[i] == 58 || (b[i] >= 48 && b[i] <= 57) { i += 1 } }
            guard i == n, hour < 24, minute < 60 else { return nil }
        }
        return Stamp(year: year, month: month, day: day, hour: hour, minute: minute, second: second)
    }

    /// How the dates of a column are written, or nil when it does not hold dates.
    public static func style(_ c: Column) -> Style? {
        guard case .text(let v) = c.values else { return nil }
        // One look settles most text columns.
        guard let first = v.first(where: { $0 != nil }) ?? nil, Style.allCases.contains(where: { parse(first, $0) != nil }) else { return nil }
        let step = max(1, v.count / 3000)
        let some = stride(from: 0, to: v.count, by: step).compactMap { v[$0] }
        let counts = Style.allCases.map { s in some.reduce(0) { $0 + (parse($1, s) == nil ? 0 : 1) } }
        guard let top = counts.max(), top > 0, Double(top) >= 0.95 * Double(some.count) else { return nil }
        let fits = zip(Style.allCases, counts).filter { $0.1 == top }.map(\.0)
        // 03.04.2024 is written with the day first. With other marks, only a day above 12 can tell.
        return fits.contains(.dayFirst) && first.contains(".") ? .dayFirst : fits[0]
    }
}
