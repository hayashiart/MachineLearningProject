import 'package:flutter/material.dart';

import '../models/prediction.dart';
import '../theme/app_colors.dart';
import '../theme/app_text_styles.dart';
import '../theme/app_theme.dart';
import '../widgets/app_card.dart';
import '../widgets/app_icons.dart';
import '../widgets/buttons.dart';
import '../widgets/numbered_tips.dart';
import '../widgets/pushed_header.dart';
import '../widgets/scan_photo.dart';
import '../widgets/status_chip.dart';
import 'app_navigation.dart';
import 'camera_screen.dart';
import 'result_screen.dart';

const _retryTips = [
  'The leaf closer, filling the frame',
  'More light and a steady hand',
  'Only one leaf in the photo',
];

/// Uncertain result. Matches design/Uncertain.dc.html.
class UncertainScreen extends StatelessWidget {
  const UncertainScreen({
    super.key,
    required this.prediction,
    required this.photoPath,
  });

  final Prediction prediction;
  final String photoPath;

  static Route<void> route(Prediction prediction, String photoPath) =>
      MaterialPageRoute<void>(
        settings: const RouteSettings(name: RouteNames.uncertain),
        builder: (_) =>
            UncertainScreen(prediction: prediction, photoPath: photoPath),
      );

  @override
  Widget build(BuildContext context) {
    final closest = prediction.top3.isNotEmpty ? prediction.top3.first : null;
    final closestCrop = closest?.crop ?? prediction.crop;
    final closestDisease = closest?.diseaseTitle ?? prediction.diseaseTitle;
    final closestPercent = closest?.percent ?? prediction.percent;
    return Scaffold(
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
            child: LayoutBuilder(
              builder: (context, constraints) => SingleChildScrollView(
                child: ConstrainedBox(
                  constraints: BoxConstraints(minHeight: constraints.maxHeight),
                  child: IntrinsicHeight(
                    child: Padding(
                      padding: const EdgeInsets.fromLTRB(
                        AppSpace.screenSide,
                        4,
                        AppSpace.screenSide,
                        28,
                      ),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          ScanPhoto(
                            path: photoPath,
                            height: 200,
                            placeholderIconSize: 60,
                          ),
                          const SizedBox(height: AppSpace.sectionGap),
                          Column(
                            mainAxisSize: MainAxisSize.min,
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              const StatusChip(status: ScanStatus.uncertain),
                              const SizedBox(height: 10),
                              Text(
                                'We could not read this leaf clearly',
                                style: AppText.uncertainTitle,
                              ),
                              const SizedBox(height: 10),
                              Text.rich(
                                TextSpan(
                                  style: AppText.body16,
                                  children: [
                                    TextSpan(
                                      text:
                                          'The closest match was $closestCrop · $closestDisease at ',
                                    ),
                                    TextSpan(
                                      text: closestPercent,
                                      style: AppText.mono(size: 16),
                                    ),
                                    const TextSpan(
                                      text: ', which is too low to call a diagnosis.',
                                    ),
                                  ],
                                ),
                              ),
                            ],
                          ),
                          const SizedBox(height: AppSpace.sectionGap),
                          const AppCard(
                            child: Gapped(
                              gap: AppSpace.cardGap,
                              children: [
                                SectionLabel('Try again with'),
                                NumberedTips(tips: _retryTips),
                              ],
                            ),
                          ),
                          const SizedBox(height: AppSpace.sectionGap),
                          const Spacer(),
                          PrimaryButton(
                            label: 'Retake photo',
                            icon: AppIcon.camera,
                            onPressed: () =>
                                returnToCamera(context, CameraScreen.route),
                          ),
                          const SizedBox(height: 10),
                          GhostButton(
                            label: 'Show the closest match anyway',
                            onPressed: () => Navigator.of(context).push(
                              ResultScreen.liveRoute(prediction, photoPath),
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }
}
