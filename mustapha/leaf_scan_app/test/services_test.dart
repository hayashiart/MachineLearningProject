import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:image/image.dart' as img;
import 'package:leaf_scan/models/prediction.dart';
import 'package:leaf_scan/services/api_service.dart';
import 'package:leaf_scan/services/history_service.dart';
import 'package:leaf_scan/services/settings_service.dart';
import 'package:sqflite_common_ffi/sqflite_ffi.dart';

void main() {
  group('HttpApiService', () {
    final settings = InMemorySettingsService(
      const AppSettings(
        baseUrl: 'http://10.0.0.5:8000/',
        showHeatmap: true,
        saveHistory: true,
      ),
    );

    test('checkHealth parses the response and trims the base url', () async {
      late Uri seen;
      final client = MockClient((req) async {
        seen = req.url;
        return http.Response(
          jsonEncode({
            'status': 'ok',
            'model': 'm',
            'device': 'cpu',
            'classes': 38,
            'threshold': 0.6,
          }),
          200,
        );
      });
      final api = HttpApiService(settings: settings, client: client);
      final info = await api.checkHealth();
      expect(seen.toString(), 'http://10.0.0.5:8000/health');
      expect(info.ok, isTrue);
      expect(info.summary, 'm · cpu');
    });

    test('checkHealth joins the models list from newer servers', () async {
      final client = MockClient(
        (_) async => http.Response(
          jsonEncode({
            'status': 'ok',
            'models': ['efficientnet_b0', 'effb0_field'],
            'device': 'mps',
            'classes': 38,
            'threshold': 0.6,
          }),
          200,
        ),
      );
      final api = HttpApiService(settings: settings, client: client);
      final info = await api.checkHealth();
      expect(info.summary, 'efficientnet_b0 + effb0_field · mps');
    });

    test('server error surfaces the error field', () async {
      final client = MockClient(
        (_) async => http.Response(jsonEncode({'error': 'Bad image'}), 400),
      );
      final api = HttpApiService(settings: settings, client: client);
      expect(
        api.checkHealth(),
        throwsA(
          isA<ServerError>().having((e) => e.message, 'message', 'Bad image'),
        ),
      );
    });

    test('socket failure becomes ServerUnreachable', () async {
      final client = MockClient(
        (_) async => throw const SocketException('refused'),
      );
      final api = HttpApiService(settings: settings, client: client);
      expect(api.checkHealth(), throwsA(isA<ServerUnreachable>()));
    });

    test('prepareUpload resizes to 800 px and encodes JPEG', () async {
      // 1x1 PNG, scaled up by a 1600x400 canvas is overkill; use a generated image.
      final tmp = await Directory.systemTemp.createTemp('leafscan');
      addTearDown(() => tmp.delete(recursive: true));
      final file = File('${tmp.path}/big.png');
      await file.writeAsBytes(_pngOfSize(1600, 400));
      final bytes = await HttpApiService.prepareUpload(file);
      expect(bytes.length, greaterThan(100));
      expect(bytes[0], 0xFF); // JPEG SOI
      expect(bytes[1], 0xD8);
      final dims = _jpegSize(bytes);
      expect(dims, (800, 200));
    });
  });

  group('SqfliteHistoryService', () {
    setUpAll(() {
      sqfliteFfiInit();
      databaseFactory = databaseFactoryFfi;
    });

    test(
      'insert copies the photo, list orders and filters, clear removes',
      () async {
        final docs = await Directory.systemTemp.createTemp('leafscan_docs');
        addTearDown(() => docs.delete(recursive: true));
        final svc = SqfliteHistoryService(
          database: await _openInMemory(),
          documentsDir: docs,
        );
        final photo = File('${docs.path}/shot.jpg')
          ..writeAsBytesSync([1, 2, 3]);

        final a = await svc.insert(
          ScanRecord(
            photoPath: photo.path,
            label: 'Tomato___Late_blight',
            crop: 'Tomato',
            disease: 'Late blight',
            confidence: 0.9,
            healthy: false,
            date: DateTime(2026, 11, 7, 10),
          ),
        );
        final b = await svc.insert(
          ScanRecord(
            photoPath: photo.path,
            label: 'Potato___healthy',
            crop: 'Potato',
            disease: 'healthy',
            confidence: 0.99,
            healthy: true,
            date: DateTime(2026, 11, 7, 11),
          ),
        );
        expect(a.id, isNotNull);
        expect(a.photoPath, isNot(photo.path));
        expect(File(a.photoPath).existsSync(), isTrue);

        final all = await svc.list();
        expect(all.map((r) => r.id), [b.id, a.id]);
        expect((await svc.list(filter: HistoryFilter.healthy)).single.id, b.id);
        expect(
          (await svc.list(filter: HistoryFilter.diseased)).single.id,
          a.id,
        );
        expect((await svc.getById(a.id!))?.label, 'Tomato___Late_blight');

        await svc.clear();
        expect(await svc.list(), isEmpty);
        expect(File(a.photoPath).existsSync(), isFalse);
      },
    );
  });
}

Future<Database> _openInMemory() async {
  return databaseFactoryFfi.openDatabase(
    inMemoryDatabasePath,
    options: OpenDatabaseOptions(
      version: 1,
      onCreate: (db, _) => db.execute('''
        CREATE TABLE scans (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          photo_path TEXT NOT NULL,
          label TEXT NOT NULL,
          crop TEXT NOT NULL,
          disease TEXT NOT NULL,
          confidence REAL NOT NULL,
          healthy INTEGER NOT NULL,
          date INTEGER NOT NULL
        )
      '''),
    ),
  );
}

/// Solid grey PNG of the given size.
List<int> _pngOfSize(int w, int h) => img.encodePng(
  img.Image(width: w, height: h)..clear(img.ColorRgb8(120, 140, 120)),
);

(int, int) _jpegSize(List<int> b) {
  var i = 2;
  while (i < b.length) {
    if (b[i] != 0xFF) {
      i++;
      continue;
    }
    final marker = b[i + 1];
    if (marker >= 0xC0 && marker <= 0xC3) {
      final h = (b[i + 5] << 8) | b[i + 6];
      final w = (b[i + 7] << 8) | b[i + 8];
      return (w, h);
    }
    final len = (b[i + 2] << 8) | b[i + 3];
    i += 2 + len;
  }
  return (0, 0);
}
