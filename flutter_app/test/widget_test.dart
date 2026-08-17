// This is a basic Flutter widget test.
//
// To perform an interaction with a widget in your test, use the WidgetTester
// utility in the flutter_test package. For example, you can send tap and scroll
// gestures. You can also use WidgetTester to find child widgets in the widget
// tree, read text, and verify that the values of widget properties are correct.

import 'package:flutter_test/flutter_test.dart';

import 'package:flutter_app/main.dart';

void main() {
  testWidgets('HeadMotion creator screen renders', (WidgetTester tester) async {
    await tester.pumpWidget(const HeadMotionApp());

    expect(find.text('HeadMotion'), findsOneWidget);
    expect(find.text('Bring a photo\nto life.'), findsOneWidget);
    expect(find.text('Add a portrait'), findsOneWidget);
    expect(find.text('Camera or gallery'), findsOneWidget);
  });
}
