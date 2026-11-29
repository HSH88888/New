// Kotlin 검증 하네스 (앱에는 필요 없음 — IntentClassifier.kt 자체 검증용)
// 사용: java -cp out:intent-classifier.jar ParityTestKt predict <model.bin> <test.tsv> <out.tsv>
//       java ... learn <model.bin> <personal.tsv> <user_adapt.bin>
//       java ... verify <model.bin> <personal.tsv> <user_adapt.bin>

import java.io.File
import java.util.Locale
import kotlin.system.measureNanoTime

private fun readTsv(path: String): List<Pair<String, String>> =
    File(path).readLines().filter { it.isNotBlank() }.map {
        val i = it.lastIndexOf('\t')
        it.substring(0, i) to it.substring(i + 1)
    }

private fun fmt(v: Float): String = String.format(Locale.US, "%.4f", v)

fun main(args: Array<String>) {
    val clf = IntentClassifier.fromFile(File(args[1]))
    when (args[0]) {
        "predict" -> {
            val rows = readTsv(args[2])
            var ok = 0
            val sb = StringBuilder()
            for ((text, label) in rows) {
                val p = clf.predict(text)
                if (p.label == label) ok++
                sb.append(text).append('\t').append(label).append('\t')
                    .append(p.label).append('\t').append(fmt(p.confidence)).append('\n')
            }
            File(args[3]).writeText(sb.toString())
            println("accuracy=${"%.4f".format(Locale.US, ok.toDouble() / rows.size)} (${ok}/${rows.size})")
            // 추론 속도
            var t = 0L
            val n = 500
            val ns = measureNanoTime {
                for (i in 0 until n) clf.predict(rows[i % rows.size].first)
            }
            t += ns
            println("latency=%.3f ms/sentence".format(Locale.US, t / 1e6 / n))
        }
        "learn" -> {
            val probes = readTsv(args[2])
            for ((text, label) in probes) {
                val fresh = IntentClassifier.fromFile(File(args[1]))
                val before = fresh.predict(text)
                var calls = 0
                while (calls < 3 && fresh.predict(text).label != label) {
                    fresh.learn(text, label)
                    calls++
                }
                println("$text\t$label\t${before.label}\t$calls\t${fresh.predict(text).label}")
            }
            // 누적 학습 후 저장
            val cum = IntentClassifier.fromFile(File(args[1]))
            for ((text, label) in probes) cum.learn(text, label)
            cum.saveAdapt(File(args[3]))
            println("adapt_size=${cum.adaptSize()} bytes=${File(args[3]).length()}")
        }
        "verify" -> {
            val probes = readTsv(args[2])
            clf.loadAdapt(File(args[3]))
            var ok = 0
            for ((text, label) in probes) {
                val p = clf.predict(text)
                if (p.label == label) ok++
                println("$text\t$label\t${p.label}\t${fmt(p.confidence)}")
            }
            println("adapt_ok=$ok/${probes.size}")
        }
    }
}
