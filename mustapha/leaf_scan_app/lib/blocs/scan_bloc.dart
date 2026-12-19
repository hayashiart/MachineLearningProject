import 'dart:io';

import 'package:equatable/equatable.dart';
import 'package:flutter_bloc/flutter_bloc.dart';

import '../models/prediction.dart';
import '../services/api_service.dart';

// ---- Events ----

sealed class ScanEvent extends Equatable {
  const ScanEvent();

  @override
  List<Object?> get props => [];
}

/// A photo was taken or picked; send it to the server.
class ScanRequested extends ScanEvent {
  const ScanRequested(this.photo);
  final File photo;

  @override
  List<Object?> get props => [photo.path];
}

/// Send the last photo again after a failure.
class ScanRetried extends ScanEvent {
  const ScanRetried();
}

// ---- States ----

sealed class ScanState extends Equatable {
  const ScanState();

  @override
  List<Object?> get props => [];
}

class ScanIdle extends ScanState {
  const ScanIdle();
}

class ScanInProgress extends ScanState {
  const ScanInProgress(this.photoPath);
  final String photoPath;

  @override
  List<Object?> get props => [photoPath];
}

class ScanSuccess extends ScanState {
  const ScanSuccess({required this.prediction, required this.photoPath});
  final Prediction prediction;
  final String photoPath;

  @override
  List<Object?> get props => [
    prediction.label,
    prediction.confidence,
    photoPath,
  ];
}

class ScanFailure extends ScanState {
  const ScanFailure({required this.error, required this.photoPath});
  final ApiException error;
  final String photoPath;

  /// Unreachable and timeout errors offer Retry and "Check server address".
  bool get isConnectionProblem =>
      error is ServerUnreachable || error is Timeout;

  @override
  List<Object?> get props => [error.message, photoPath];
}

/// Runs one `/predict` call per photo.
class ScanBloc extends Bloc<ScanEvent, ScanState> {
  ScanBloc(this._api) : super(const ScanIdle()) {
    on<ScanRequested>((event, emit) => _predict(event.photo, emit));
    on<ScanRetried>((event, emit) {
      final photo = _lastPhoto;
      if (photo != null) return _predict(photo, emit);
    });
  }

  final ApiService _api;
  File? _lastPhoto;

  Future<void> _predict(File photo, Emitter<ScanState> emit) async {
    _lastPhoto = photo;
    emit(ScanInProgress(photo.path));
    try {
      final prediction = await _api.predict(photo);
      emit(ScanSuccess(prediction: prediction, photoPath: photo.path));
    } on ApiException catch (e) {
      emit(ScanFailure(error: e, photoPath: photo.path));
    }
  }
}
