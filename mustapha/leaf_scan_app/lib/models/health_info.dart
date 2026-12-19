/// The `/health` response.
class HealthInfo {
  const HealthInfo({
    required this.status,
    required this.model,
    required this.device,
    required this.classes,
    required this.threshold,
  });

  factory HealthInfo.fromJson(Map<String, dynamic> json) => HealthInfo(
    status: json['status'] as String? ?? '',
    model: _modelName(json),
    device: json['device'] as String? ?? '',
    classes: (json['classes'] as num?)?.toInt() ?? 0,
    threshold: (json['threshold'] as num?)?.toDouble() ?? 0,
  );

  /// The server used to send one `model` string; it now sends a `models`
  /// list of every loaded checkpoint. Show them joined either way.
  static String _modelName(Map<String, dynamic> json) {
    final list = json['models'];
    if (list is List && list.isNotEmpty) return list.join(' + ');
    return json['model'] as String? ?? '';
  }

  final String status;
  final String model;
  final String device;
  final int classes;
  final double threshold;

  bool get ok => status == 'ok';

  /// `EfficientNet-B0 · mps` style text for the Settings banner.
  String get summary => '$model · $device';
}
