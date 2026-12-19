import 'package:equatable/equatable.dart';
import 'package:flutter_bloc/flutter_bloc.dart';

import '../models/health_info.dart';
import '../services/api_service.dart';

enum HealthStatus { unknown, checking, connected, offline }

class HealthState extends Equatable {
  const HealthState({
    this.status = HealthStatus.unknown,
    this.info,
    this.error,
  });

  final HealthStatus status;
  final HealthInfo? info;
  final String? error;

  bool get connected => status == HealthStatus.connected;

  @override
  List<Object?> get props => [status, info?.summary, error];
}

/// Pings `/health`. Home calls [check] on open and on resume.
class HealthCubit extends Cubit<HealthState> {
  HealthCubit(this._api) : super(const HealthState());

  final ApiService _api;
  int _generation = 0;

  Future<void> check() async {
    final gen = ++_generation;
    emit(HealthState(status: HealthStatus.checking, info: state.info));
    try {
      final info = await _api.checkHealth();
      if (gen != _generation || isClosed) return;
      if (info.ok) {
        emit(HealthState(status: HealthStatus.connected, info: info));
      } else {
        emit(
          HealthState(
            status: HealthStatus.offline,
            error: 'Server status: ${info.status}',
          ),
        );
      }
    } on ApiException catch (e) {
      if (gen != _generation || isClosed) return;
      emit(HealthState(status: HealthStatus.offline, error: e.message));
    }
  }
}
