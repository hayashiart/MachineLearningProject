import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;
import 'package:image/image.dart' as img;

import '../models/health_info.dart';
import '../models/prediction.dart';
import 'settings_service.dart';

/// Typed errors thrown by [ApiService].
sealed class ApiException implements Exception {
  const ApiException(this.message);
  final String message;

  @override
  String toString() => message;
}

/// No server answered at the configured address.
class ServerUnreachable extends ApiException {
  const ServerUnreachable([super.message = 'Could not reach the server.']);
}

/// The server did not answer within the time limit.
class Timeout extends ApiException {
  const Timeout([super.message = 'The server took too long to answer.']);
}

/// The server answered with an error (the `error` field, or the HTTP status).
class ServerError extends ApiException {
  const ServerError(super.message);
}

abstract class ApiService {
  Future<HealthInfo> checkHealth();
  Future<Prediction> predict(File image);
}

class HttpApiService implements ApiService {
  HttpApiService({required this.settings, http.Client? client})
    : _client = client ?? http.Client();

  static const Duration timeout = Duration(seconds: 15);
  static const int maxSide = 800;
  static const int jpegQuality = 85;

  /// Which server checkpoint answers. The server loads several models and
  /// averages them by default; the field-trained one is far more reliable on
  /// phone photos, so ask for it alone.
  static const String model = 'effb0_field';

  final SettingsService settings;
  final http.Client _client;

  Future<Uri> _uri(String path) async {
    final s = await settings.load();
    var base = s.baseUrl.trim();
    if (base.endsWith('/')) base = base.substring(0, base.length - 1);
    if (!base.startsWith('http://') && !base.startsWith('https://')) {
      base = 'http://$base';
    }
    final uri = Uri.tryParse('$base$path');
    if (uri == null || uri.host.isEmpty) {
      throw const ServerUnreachable('The server address is not valid.');
    }
    return uri;
  }

  @override
  Future<HealthInfo> checkHealth() async {
    final uri = await _uri('/health');
    final response = await _send(() => _client.get(uri));
    return HealthInfo.fromJson(_decode(response));
  }

  @override
  Future<Prediction> predict(File image) async {
    final uri = await _uri('/predict');
    final bytes = await prepareUpload(image);
    final response = await _send(() async {
      final request = http.MultipartRequest('POST', uri)
        ..fields['model'] = model
        ..files.add(
          http.MultipartFile.fromBytes('image', bytes, filename: 'leaf.jpg'),
        );
      final streamed = await _client.send(request).timeout(timeout);
      return http.Response.fromStream(streamed);
    });
    return Prediction.fromJson(_decode(response));
  }

  /// Reads the photo, bakes EXIF orientation, resizes to [maxSide] on the
  /// long side and re-encodes as JPEG at [jpegQuality]. Runs in an isolate.
  static Future<Uint8List> prepareUpload(File image) async {
    final raw = await image.readAsBytes();
    return compute(_resizeAndEncode, raw);
  }

  static Uint8List _resizeAndEncode(Uint8List raw) {
    var decoded = img.decodeImage(raw);
    if (decoded == null) {
      throw const ServerError('The photo could not be read.');
    }
    decoded = img.bakeOrientation(decoded);
    final longest = decoded.width > decoded.height
        ? decoded.width
        : decoded.height;
    if (longest > maxSide) {
      decoded = decoded.width >= decoded.height
          ? img.copyResize(
              decoded,
              width: maxSide,
              interpolation: img.Interpolation.linear,
            )
          : img.copyResize(
              decoded,
              height: maxSide,
              interpolation: img.Interpolation.linear,
            );
    }
    return Uint8List.fromList(img.encodeJpg(decoded, quality: jpegQuality));
  }

  Future<http.Response> _send(Future<http.Response> Function() call) async {
    try {
      return await call().timeout(timeout);
    } on TimeoutException {
      throw const Timeout();
    } on SocketException catch (e) {
      throw ServerUnreachable(
        'Could not reach the server (${e.osError?.message ?? e.message}).',
      );
    } on HandshakeException {
      throw const ServerUnreachable('Could not reach the server (TLS error).');
    } on http.ClientException catch (e) {
      throw ServerUnreachable('Could not reach the server (${e.message}).');
    }
  }

  Map<String, dynamic> _decode(http.Response response) {
    Map<String, dynamic>? body;
    try {
      final parsed = jsonDecode(utf8.decode(response.bodyBytes));
      if (parsed is Map<String, dynamic>) body = parsed;
    } on FormatException {
      body = null;
    }
    if (response.statusCode >= 200 && response.statusCode < 300) {
      if (body == null) {
        throw const ServerError('The server sent an unexpected answer.');
      }
      return body;
    }
    final message = body?['error'] as String?;
    throw ServerError(message ?? 'Server error ${response.statusCode}.');
  }
}
