import 'package:equatable/equatable.dart';
import 'package:flutter_bloc/flutter_bloc.dart';

import '../models/prediction.dart';
import 'history_cubit.dart';

class ResultState extends Equatable {
  const ResultState({
    required this.showHeatmap,
    this.saving = false,
    this.saved = false,
    this.saveError,
  });

  final bool showHeatmap;
  final bool saving;
  final bool saved;
  final String? saveError;

  ResultState copyWith({
    bool? showHeatmap,
    bool? saving,
    bool? saved,
    String? saveError,
  }) => ResultState(
    showHeatmap: showHeatmap ?? this.showHeatmap,
    saving: saving ?? this.saving,
    saved: saved ?? this.saved,
    saveError: saveError ?? this.saveError,
  );

  @override
  List<Object?> get props => [showHeatmap, saving, saved, saveError];
}

/// Per-screen state for a live Result: heatmap toggle and the one-time save.
class ResultCubit extends Cubit<ResultState> {
  ResultCubit({
    required this.prediction,
    required this.photoPath,
    required bool showHeatmapByDefault,
    required this._saveToHistory,
    required this._history,
  }) : super(
         ResultState(
           showHeatmap: showHeatmapByDefault && prediction.hasHeatmap,
         ),
       );

  final Prediction prediction;
  final String photoPath;
  final HistoryCubit _history;
  final bool _saveToHistory;
  bool _saveStarted = false;

  void setShowHeatmap(bool value) =>
      emit(state.copyWith(showHeatmap: value && prediction.hasHeatmap));

  /// Inserts the scan once. Safe to call more than once.
  Future<void> saveOnce() async {
    if (_saveStarted || !_saveToHistory) return;
    _saveStarted = true;
    emit(state.copyWith(saving: true));
    try {
      await _history.save(
        ScanRecord.fromPrediction(prediction, photoPath: photoPath),
      );
      if (isClosed) return;
      emit(state.copyWith(saving: false, saved: true));
    } catch (e) {
      if (isClosed) return;
      emit(
        state.copyWith(
          saving: false,
          saveError: 'Could not save to History: $e',
        ),
      );
    }
  }
}
