/// Formats a scan date the way the mockups show it:
/// `today 10:42`, `10:42` (when [withToday] is false), or `3 Nov`.
String formatScanTime(DateTime t, {DateTime? now, bool withToday = true}) {
  final n = now ?? DateTime.now();
  final sameDay = t.year == n.year && t.month == n.month && t.day == n.day;
  if (sameDay) {
    final hh = t.hour.toString().padLeft(2, '0');
    final mm = t.minute.toString().padLeft(2, '0');
    return withToday ? 'today $hh:$mm' : '$hh:$mm';
  }
  const months = [
    'Jan',
    'Feb',
    'Mar',
    'Apr',
    'May',
    'Jun',
    'Jul',
    'Aug',
    'Sep',
    'Oct',
    'Nov',
    'Dec',
  ];
  final day = '${t.day} ${months[t.month - 1]}';
  return t.year == n.year ? day : '$day ${t.year}';
}

bool isSameDay(DateTime a, DateTime b) =>
    a.year == b.year && a.month == b.month && a.day == b.day;
