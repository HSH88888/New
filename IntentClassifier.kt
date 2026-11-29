// IntentClassifier.kt — 1MB 한국어 의도 분류기 (순수 Kotlin, 외부 라이브러리 0개)
//
// model.bin(<=1MB)만 읽어 추론하고, learn()으로 사용자 말투 보정 가중치(user_adapt.bin)를
// 즉시 누적한다. 안드로이드 앱에 이 파일 하나만 복붙하면 된다.
//
// model.bin (리틀엔디언):
//   "IKM1" | i32 buckets | i32 classes | f32 scale | f32 temp | i32 labelLen |
//   labelLen바이트('\n'로 연결된 라벨) | int8 weights[classes*buckets] (class-major)
// user_adapt.bin:
//   "IKA1" | i32 buckets | i32 classes | i32 count | count*(i32 bucket + int8[classes])
//
// 사용 예:
//   val clf = IntentClassifier.fromFile(File(filesDir, "model.bin"))
//   val p = clf.predict("엄마한테 전화해줘")      // p.label == "CALL"
//   clf.learn("엄니 폰 좀 똑딱여줘", "CALL")      // 1스텝 자기 학습
//   clf.saveAdapt(File(filesDir, "user_adapt.bin"))

import java.io.File
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp

class IntentClassifier private constructor(modelBytes: ByteArray) {

    val labels: List<String>
    private val buckets: Int
    private val classes: Int
    private val scale: Float
    private val temp: Float
    private val weights: ByteArray
    private var delta: HashMap<Int, IntArray> = HashMap()

    /** 추론 결과. probs는 labels와 같은 순서. */
    class Prediction(
        val label: String,
        val confidence: Float,
        val probs: FloatArray,
        private val names: List<String>,
    ) {
        fun top(k: Int = 3): List<Pair<String, Float>> =
            probs.withIndex().sortedByDescending { it.value }.take(k)
                .map { Pair(names[it.index], it.value) }
    }

    init {
        val buf = ByteBuffer.wrap(modelBytes).order(ByteOrder.LITTLE_ENDIAN)
        val magic = ByteArray(4)
        buf.get(magic)
        require(String(magic, Charsets.US_ASCII) == "IKM1") { "model.bin 형식이 아닙니다" }
        buckets = buf.int
        classes = buf.int
        scale = buf.float
        temp = buf.float
        val labelLen = buf.int
        val lb = ByteArray(labelLen)
        buf.get(lb)
        labels = String(lb, Charsets.UTF_8).split("\n")
        require(labels.size == classes) { "라벨 수가 클래스 수와 다릅니다" }
        val need = classes * buckets
        weights = ByteArray(need)
        buf.get(weights)
    }

    fun predict(text: String): Prediction {
        val s = scores(text)
        val p = probs(s)
        return Prediction(labels[argmax(p)], p[argmax(p)], p, labels)
    }

    fun predictLabel(text: String): String = predict(text).label

    /**
     * 정정 피드백 1스텝(적응형 퍼셉트론 델타). 이미 맞히면 아무 것도 하지 않고 false.
     * 사용자별 가중치는 delta에 누적되며 saveAdapt()로 저장한다.
     */
    fun learn(text: String, label: String, step: Int = STEP): Boolean {
        val y = labels.indexOf(label)
        require(y >= 0) { "알 수 없는 의도: $label" }
        val pred = argmax(scores(text))
        if (pred == y) return false
        val agg = HashMap<Int, Int>()
        for (f in featurize(text)) {
            val h = fnv1a(f)
            val b = bucket(h)
            agg[b] = (agg[b] ?: 0) + sign(h)
        }
        for ((b, sg) in agg) {
            val d = delta.getOrPut(b) { IntArray(classes) }
            d[y] = clamp8(d[y] + step * sg)
            d[pred] = clamp8(d[pred] - step * sg)
        }
        return true
    }

    fun adaptSize(): Int = delta.size

    fun resetAdapt() = delta.clear()

    fun saveAdapt(file: File) {
        val buf = ByteBuffer.allocate(16 + delta.size * (4 + classes)).order(ByteOrder.LITTLE_ENDIAN)
        buf.put("IKA1".toByteArray(Charsets.US_ASCII))
        buf.putInt(buckets)
        buf.putInt(classes)
        buf.putInt(delta.size)
        for (b in delta.keys.sorted()) {
            buf.putInt(b)
            for (v in delta[b]!!) buf.put(v.toByte())
        }
        file.writeBytes(buf.array())
    }

    fun loadAdapt(file: File) {
        val buf = ByteBuffer.wrap(file.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
        val magic = ByteArray(4)
        buf.get(magic)
        require(String(magic, Charsets.US_ASCII) == "IKA1") { "user_adapt.bin 형식이 아닙니다" }
        val b = buf.int
        val c = buf.int
        val n = buf.int
        require(b == buckets && c == classes) { "모델과 적응 파일의 구조가 다릅니다" }
        val map = HashMap<Int, IntArray>(n * 2)
        repeat(n) {
            val key = buf.int
            map[key] = IntArray(c) { buf.get().toInt() }
        }
        delta = map
    }

    // ------------------------------------------------------------ 내부
    private fun scores(text: String): FloatArray {
        val acc = IntArray(classes)
        for (f in featurize(text)) {
            val h = fnv1a(f)
            val b = bucket(h)
            val sg = sign(h)
            val d = delta[b]
            if (d == null) {
                for (c in 0 until classes) acc[c] += sg * weights[c * buckets + b].toInt()
            } else {
                for (c in 0 until classes) acc[c] += sg * (weights[c * buckets + b].toInt() + d[c])
            }
        }
        return FloatArray(classes) { scale * acc[it] }
    }

    private fun probs(s: FloatArray): FloatArray {
        var m = Float.NEGATIVE_INFINITY
        for (v in s) if (v * temp > m) m = v * temp
        val e = DoubleArray(classes) { exp((s[it] * temp - m).toDouble()) }
        var sum = 0.0
        for (v in e) sum += v
        return FloatArray(classes) { (e[it] / sum).toFloat() }
    }

    private fun argmax(s: FloatArray): Int {
        var k = 0
        for (c in 1 until s.size) if (s[c] > s[k]) k = c
        return k
    }

    private fun bucket(h: Int): Int = ((h.toLong() and 0xFFFFFFFFL) % buckets).toInt()

    companion object {
        const val STEP = 6
        private const val CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
        private const val JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
        private const val JONG = "ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"

        @JvmStatic
        fun fromFile(file: File): IntentClassifier = IntentClassifier(file.readBytes())

        @JvmStatic
        fun fromBytes(bytes: ByteArray): IntentClassifier = IntentClassifier(bytes)

        @JvmStatic
        fun fromStream(input: InputStream): IntentClassifier = IntentClassifier(input.readBytes())

        /** 소문자화 + 한글 음절/영숫자만 남기고 공백 정리 (Python/Rust와 동일). */
        internal fun normalize(text: String): String {
            val sb = StringBuilder(text.length)
            for (ch in text.lowercase()) {
                if ((ch in 'a'..'z') || (ch in '0'..'9') || (ch in '\uAC00'..'\uD7A3')) sb.append(ch)
                else sb.append(' ')
            }
            val out = StringBuilder(sb.length)
            var pendingSpace = false
            for (ch in sb) {
                if (ch == ' ') {
                    if (out.isNotEmpty()) pendingSpace = true
                } else {
                    if (pendingSpace) { out.append(' '); pendingSpace = false }
                    out.append(ch)
                }
            }
            return out.toString()
        }

        internal fun jamoString(compact: String): String {
            val sb = StringBuilder(compact.length * 3)
            for (ch in compact) {
                val code = ch.code - 0xAC00
                if (code in 0..11171) {
                    sb.append(CHO[code / 588])
                    sb.append(JUNG[(code % 588) / 28])
                    val j = code % 28
                    sb.append(if (j == 0) '·' else JONG[j - 1])
                } else {
                    sb.append(ch)
                }
            }
            return sb.toString()
        }

        internal fun featurize(text: String): List<String> {
            val s = normalize(text)
            val compact = s.replace(" ", "")
            val feats = ArrayList<String>(compact.length * 7 + 8)
            val n = compact.length
            for (k in 2..4) for (i in 0..n - k) feats.add("c$k:" + compact.substring(i, i + k))
            if (s.isNotEmpty()) {
                val toks = s.split(' ')
                for (i in toks.indices) {
                    feats.add("w:" + toks[i])
                    if (i + 1 < toks.size) feats.add("b:" + toks[i] + "_" + toks[i + 1])
                }
            }
            val jam = jamoString(compact)
            for (k in 3..6) for (i in 0..jam.length - k) feats.add("j$k:" + jam.substring(i, i + k))
            return feats
        }

        internal fun fnv1a(s: String): Int {
            var h = 0x811C9DC5.toInt()
            for (b in s.toByteArray(Charsets.UTF_8)) {
                h = (h xor (b.toInt() and 0xFF)) * 16777619
            }
            return h
        }

        internal fun sign(h: Int): Int = if ((h ushr 16) and 1 == 0) 1 else -1

        private fun clamp8(v: Int): Int = if (v < -127) -127 else if (v > 127) 127 else v
    }
}
