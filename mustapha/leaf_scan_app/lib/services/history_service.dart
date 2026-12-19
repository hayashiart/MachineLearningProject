import 'dart:io';

import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';
import 'package:sqflite/sqflite.dart';

import '../models/prediction.dart';

enum HistoryFilter { all, diseased, healthy }

abstract class HistoryService {
  /// Copies the photo into the app documents folder and inserts the record.
  /// Returns the record with its database id and the new photo path.
  Future<ScanRecord> insert(ScanRecord record);

  /// Newest first.
  Future<List<ScanRecord>> list({HistoryFilter filter = HistoryFilter.all});

  Future<ScanRecord?> getById(int id);

  /// Removes every record and the copied photos.
  Future<void> clear();
}

class SqfliteHistoryService implements HistoryService {
  SqfliteHistoryService({Database? database, Directory? documentsDir})
    : this._(database, documentsDir);

  SqfliteHistoryService._(this._database, this._documentsDir);

  static const _table = 'scans';
  Database? _database;
  final Directory? _documentsDir;

  Future<Database> get _db async {
    final existing = _database;
    if (existing != null) return existing;
    final dir = await getDatabasesPath();
    final db = await openDatabase(
      p.join(dir, 'leafscan.db'),
      version: 1,
      onCreate: (db, _) => db.execute('''
        CREATE TABLE $_table (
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
    );
    _database = db;
    return db;
  }

  Future<Directory> get _scansDir async {
    final docs = _documentsDir ?? await getApplicationDocumentsDirectory();
    final dir = Directory(p.join(docs.path, 'scans'));
    if (!await dir.exists()) await dir.create(recursive: true);
    return dir;
  }

  @override
  Future<ScanRecord> insert(ScanRecord record) async {
    final dir = await _scansDir;
    final name = '${record.date.millisecondsSinceEpoch}_${record.label}.jpg';
    final target = p.join(dir.path, name);
    var photoPath = record.photoPath;
    final source = File(record.photoPath);
    if (await source.exists() &&
        p.normalize(source.path) != p.normalize(target)) {
      await source.copy(target);
      photoPath = target;
    }
    final toSave = ScanRecord(
      photoPath: photoPath,
      label: record.label,
      crop: record.crop,
      disease: record.disease,
      confidence: record.confidence,
      healthy: record.healthy,
      date: record.date,
    );
    final id = await (await _db).insert(_table, toSave.toMap());
    return toSave.copyWith(id: id);
  }

  @override
  Future<List<ScanRecord>> list({
    HistoryFilter filter = HistoryFilter.all,
  }) async {
    final where = switch (filter) {
      HistoryFilter.all => null,
      HistoryFilter.diseased => 'healthy = 0',
      HistoryFilter.healthy => 'healthy = 1',
    };
    final rows = await (await _db).query(
      _table,
      where: where,
      orderBy: 'date DESC, id DESC',
    );
    return [for (final row in rows) ScanRecord.fromMap(row)];
  }

  @override
  Future<ScanRecord?> getById(int id) async {
    final rows = await (await _db).query(
      _table,
      where: 'id = ?',
      whereArgs: [id],
      limit: 1,
    );
    return rows.isEmpty ? null : ScanRecord.fromMap(rows.first);
  }

  @override
  Future<void> clear() async {
    final db = await _db;
    final rows = await db.query(_table, columns: ['photo_path']);
    await db.delete(_table);
    for (final row in rows) {
      final path = row['photo_path'] as String?;
      if (path == null) continue;
      final file = File(path);
      if (await file.exists()) {
        try {
          await file.delete();
        } on FileSystemException {
          // A missing or locked file should not stop the clear.
        }
      }
    }
  }
}

/// In-memory history for tests.
class InMemoryHistoryService implements HistoryService {
  InMemoryHistoryService([List<ScanRecord>? initial])
    : _records = [...?initial];

  final List<ScanRecord> _records;
  int _nextId = 1;

  @override
  Future<ScanRecord> insert(ScanRecord record) async {
    final saved = record.copyWith(id: _nextId++);
    _records.add(saved);
    return saved;
  }

  @override
  Future<List<ScanRecord>> list({
    HistoryFilter filter = HistoryFilter.all,
  }) async {
    final out =
        _records
            .where(
              (r) => switch (filter) {
                HistoryFilter.all => true,
                HistoryFilter.diseased => !r.healthy,
                HistoryFilter.healthy => r.healthy,
              },
            )
            .toList()
          ..sort((a, b) => b.date.compareTo(a.date));
    return out;
  }

  @override
  Future<ScanRecord?> getById(int id) async {
    for (final r in _records) {
      if (r.id == id) return r;
    }
    return null;
  }

  @override
  Future<void> clear() async => _records.clear();
}
