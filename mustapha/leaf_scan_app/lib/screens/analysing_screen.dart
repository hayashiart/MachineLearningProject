import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter_bloc/flutter_bloc.dart';

import '../blocs/scan_bloc.dart';
import '../services/api_service.dart';
import '../theme/app_colors.dart';
import '../theme/app_text_styles.dart';
import '../theme/app_theme.dart';
import '../widgets/app_card.dart';
import '../widgets/app_icons.dart';
import '../widgets/bottom_nav.dart';
import '../widgets/buttons.dart';
import '../widgets/pushed_header.dart';
import '../widgets/scan_photo.dart';
import 'app_navigation.dart';
import 'result_screen.dart';
import 'uncertain_screen.dart';

/// Full-screen "Analysing leaf..." state. Sends the photo to `/predict` and
/// replaces itself with Result or Uncertain, or shows the error with actions.
class AnalysingScreen extends StatelessWidget {
  const AnalysingScreen({super.key, required this.photo});

  final File photo;

  static Route<void> route(File photo) => MaterialPageRoute<void>(
    settings: const RouteSettings(name: RouteNames.analysing),
    builder: (context) => BlocProvider(
      create: (context) =>
          ScanBloc(context.read<ApiService>())..add(ScanRequested(photo)),
      child: AnalysingScreen(photo: photo),
    ),
  );

  @override
  Widget build(BuildContext context) {
    return BlocListener<ScanBloc, ScanState>(
      listener: (context, state) {
        if (state is ScanSuccess) {
          final next = state.prediction.uncertain
              ? UncertainScreen.route(state.prediction, state.photoPath)
              : ResultScreen.liveRoute(state.prediction, state.photoPath);
          Navigator.of(context).pushReplacement(next);
        }
      },
      child: Scaffold(
        backgroundColor: AppColors.background,
        body: Column(
          children: [
            PushedHeader(
              title: 'Result',
              leadingIcon: AppIcon.chevronLeft,
              leadingLabel: 'Back',
              onLeading: () => Navigator.of(context).pop(),
            ),
            Expanded(
              child: Padding(
                padding: const EdgeInsets.fromLTRB(
                  AppSpace.screenSide,
                  4,
                  AppSpace.screenSide,
                  28,
                ),
                child: BlocBuilder<ScanBloc, ScanState>(
                  builder: (context, state) => switch (state) {
                    ScanFailure f => _Failure(state: f),
                    _ => _Progress(photoPath: photo.path),
                  },
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _Progress extends StatelessWidget {
  const _Progress({required this.photoPath});

  final String photoPath;

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        ScanPhoto(path: photoPath, height: 250),
        const Spacer(),
        const Center(
          child: SizedBox(
            width: 36,
            height: 36,
            child: CircularProgressIndicator(
              strokeWidth: 3,
              color: AppColors.primary,
            ),
          ),
        ),
        const SizedBox(height: 20),
        Text(
          'Analysing leaf...',
          textAlign: TextAlign.center,
          style: AppText.display(size: 28, lineHeight: 1.1),
        ),
        const SizedBox(height: 8),
        Text(
          'Sending the photo to the LeafScan server.',
          textAlign: TextAlign.center,
          style: AppText.body16,
        ),
        const Spacer(),
      ],
    );
  }
}

class _Failure extends StatelessWidget {
  const _Failure({required this.state});

  final ScanFailure state;

  @override
  Widget build(BuildContext context) {
    final connection = state.isConnectionProblem;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        ScanPhoto(path: state.photoPath, height: 200, placeholderIconSize: 60),
        const SizedBox(height: AppSpace.sectionGap),
        Text(
          connection
              ? 'Could not reach the server'
              : 'The server could not analyse this photo',
          style: AppText.uncertainTitle,
        ),
        const SizedBox(height: 10),
        Text(state.error.message, style: AppText.body16),
        if (connection) ...[
          const SizedBox(height: AppSpace.sectionGap),
          const AppCard(
            child: Gapped(
              gap: AppSpace.cardGap,
              children: [SectionLabel('Check that'), _CheckList()],
            ),
          ),
        ],
        const Spacer(),
        if (connection) ...[
          PrimaryButton(
            label: 'Retry',
            icon: AppIcon.refresh,
            onPressed: () => context.read<ScanBloc>().add(const ScanRetried()),
          ),
          const SizedBox(height: 10),
          OutlineButton(
            label: 'Check server address',
            icon: AppIcon.sliders,
            height: 52,
            onPressed: () => showTab(context, AppTab.settings),
          ),
        ] else
          PrimaryButton(
            label: 'Try another photo',
            icon: AppIcon.camera,
            onPressed: () => Navigator.of(context).pop(),
          ),
      ],
    );
  }
}

class _CheckList extends StatelessWidget {
  const _CheckList();

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: [
        _line('The server is running: python -m server.main'),
        const SizedBox(height: 10),
        _line('The phone and the computer are on the same Wi-Fi'),
        const SizedBox(height: 10),
        _line('The address in Settings matches the computer'),
      ],
    );
  }

  Widget _line(String text) => Text(text, style: AppText.body15);
}
