import 'package:equatable/equatable.dart';
import 'package:flutter_bloc/flutter_bloc.dart';

import '../models/prediction.dart';
import '../services/history_service.dart';

class HistoryState extends Equatable {
  const HistoryState({
    this.loading = true,
    this.records = const [],
    this.filter = HistoryFilter.all,
    this.total = 0,
    this.latest,
    this.error,
    this.clearing = false,
  });

  final bool loading;

  /// Records matching [filter], newest first.
  final List<ScanRecord> records;
  final HistoryFilter filter;

  /// Count of all saved scans, regardless of filter.
  final int total;

  /// Newest scan overall, for the Home "Last scan" row.
  final ScanRecord? latest;
  final String? error;
  final bool clearing;

  HistoryState copyWith({
    bool? loading,
    List<ScanRecord>? records,
    HistoryFilter? filter,
    int? total,
    ScanRecord? latest,
    bool clearLatest = false,
    String? error,
    bool clearError = false,
    bool? clearing,
  }) => HistoryState(
    loading: loading ?? this.loading,
    records: records ?? this.records,
    filter: filter ?? this.filter,
    total: total ?? this.total,
    latest: clearLatest ? null : (latest ?? this.latest),
    error: clearError ? null : (error ?? this.error),
    clearing: clearing ?? this.clearing,
  );

  @override
  List<Object?> get props => [
    loading,
    records,
    filter,
    total,
    latest?.id,
    error,
    clearing,
  ];
}

class HistoryCubit extends Cubit<HistoryState> {
  HistoryCubit(this._history) : super(const HistoryState());

  final HistoryService _history;

  Future<void> load() => _reload(state.filter);

  Future<void> setFilter(HistoryFilter filter) => _reload(filter);

  Future<void> _reload(HistoryFilter filter) async {
    emit(state.copyWith(loading: true, filter: filter, clearError: true));
    try {
      final all = await _history.list();
      final records = filter == HistoryFilter.all
          ? all
          : await _history.list(filter: filter);
      if (isClosed) return;
      emit(
        state.copyWith(
          loading: false,
          records: records,
          filter: filter,
          total: all.length,
          latest: all.isEmpty ? null : all.first,
          clearLatest: all.isEmpty,
        ),
      );
    } catch (e) {
      if (isClosed) return;
      emit(state.copyWith(loading: false, error: 'Could not load history: $e'));
    }
  }

  /// Inserts and refreshes. Returns the saved record.
  Future<ScanRecord> save(ScanRecord record) async {
    final saved = await _history.insert(record);
    await load();
    return saved;
  }

  Future<void> clear() async {
    emit(state.copyWith(clearing: true, clearError: true));
    try {
      await _history.clear();
    } catch (e) {
      if (isClosed) return;
      emit(
        state.copyWith(clearing: false, error: 'Could not clear history: $e'),
      );
      return;
    }
    if (isClosed) return;
    emit(state.copyWith(clearing: false));
    await load();
  }
}
