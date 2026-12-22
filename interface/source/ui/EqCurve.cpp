#include "EqCurve.h"

#include <cmath>
#include <complex>

const double MIN_FREQ = 20.0;
const double MAX_FREQ = 20000.0;
const double GAIN_RANGE_DB = 30.0;       // the curve's y axis: -30 to +30 dB (bands can add up past 20)
const float SPECTRUM_TOP_DB = 0.0f;      // the analyzer's y axis: -100 to 0 dBFS
const float SPECTRUM_BOTTOM_DB = -100.0f;
const double GLIDE_SECONDS = 0.7;        // how long the picture takes to reach a query's setting
const float NODE_RADIUS = 7.0f;
const float GRAB_DISTANCE = 16.0f;       // how close the mouse must be to grab a dot

const char* const BAND_NAMES[NUM_BANDS] = { "Low shelf", "Band 1", "Band 2", "Band 3", "Band 4", "High shelf" };
const char* const KNOB_SUFFIXES[3] = { "_gain_db", "_cutoff_freq", "_q_factor" };

static juce::Colour bandColour (int band)
{
    const juce::uint32 colours[NUM_BANDS] = { 0xffe8a33d, 0xffe0605a, 0xffc46bd8, 0xff5b8def, 0xff3fbfa8, 0xff8bc34a };
    return juce::Colour (colours[band]);
}

static juce::String formatFreq (double freq)
{
    if (freq >= 1000.0)
        return juce::String (freq / 1000.0, freq >= 10000.0 ? 1 : 2) + " kHz";
    return juce::String (juce::roundToInt (freq)) + " Hz";
}

//==============================================================================

EqCurve::EqCurve (PluginProcessor& p)
    : processorRef (p),
      inputHistory ((size_t) FFT_SIZE, 0.0f),
      outputHistory ((size_t) FFT_SIZE, 0.0f),
      inputSpectrumDb ((size_t) FFT_SIZE / 2 + 1, SPECTRUM_BOTTOM_DB),
      outputSpectrumDb ((size_t) FFT_SIZE / 2 + 1, SPECTRUM_BOTTOM_DB),
      fftData ((size_t) FFT_SIZE * 2, 0.0f),
      incoming (32768, 0.0f)
{
    for (int band = 0; band < NUM_BANDS; ++band)
    {
        for (int k = 0; k < 3; ++k)
        {
            parameters[band][k] = processorRef.parameters.getParameter (PluginProcessor::bandName (band) + KNOB_SUFFIXES[k]);
            jassert (parameters[band][k] != nullptr);
        }
    }

    // start by showing the current setting, without a glide
    readParameters (shown);
    lastQueryCount = processorRef.queryCount;

    startTimerHz (60);
}

EqCurve::~EqCurve()
{
    stopTimer();
}

//==============================================================================
// What the display shows

void EqCurve::readParameters (float values[NUM_BANDS][3]) const
{
    for (int band = 0; band < NUM_BANDS; ++band)
        for (int k = 0; k < 3; ++k)
            values[band][k] = parameters[band][k]->convertFrom0to1 (parameters[band][k]->getValue());
}

// Normally the display shows the parameters as they are. After a text query it glides from the
// old setting to the new one instead (frequency and Q on a log scale, so the movement looks even).
void EqCurve::updateShownValues()
{
    float actual[NUM_BANDS][3];
    readParameters (actual);
    double now = juce::Time::getMillisecondCounterHiRes() / 1000.0;

    if (processorRef.queryCount != lastQueryCount)
    {
        lastQueryCount = processorRef.queryCount;
        for (int band = 0; band < NUM_BANDS; ++band)
        {
            for (int k = 0; k < 3; ++k)
            {
                glideFrom[band][k] = shown[band][k];
                glideTo[band][k] = actual[band][k];
            }
        }
        glideStart = now;
        gliding = true;
    }

    if (gliding)
    {
        // Something else moved the parameters during the glide (the mouse, automation): stop gliding.
        for (int band = 0; band < NUM_BANDS; ++band)
            for (int k = 0; k < 3; ++k)
                if (std::abs (actual[band][k] - glideTo[band][k]) > 1e-4f * std::abs (glideTo[band][k]) + 1e-4f)
                    gliding = false;
    }

    if (gliding)
    {
        double t = (now - glideStart) / GLIDE_SECONDS;
        if (t >= 1.0)
        {
            gliding = false;
        }
        else
        {
            double eased = t * t * (3.0 - 2.0 * t); // smoothstep: starts and ends slowly
            for (int band = 0; band < NUM_BANDS; ++band)
            {
                for (int k = 0; k < 3; ++k)
                {
                    double from = glideFrom[band][k];
                    double to = glideTo[band][k];
                    if (k == GAIN)
                        shown[band][k] = (float) (from + (to - from) * eased);
                    else
                        shown[band][k] = (float) std::exp (std::log (from) + (std::log (to) - std::log (from)) * eased);
                }
            }
            return;
        }
    }

    for (int band = 0; band < NUM_BANDS; ++band)
        for (int k = 0; k < 3; ++k)
            shown[band][k] = actual[band][k];
}

double EqCurve::displaySampleRate() const
{
    double sampleRate = processorRef.getSampleRate();
    return sampleRate > 0.0 ? sampleRate : 44100.0;
}

// The same filters the processor runs (see PluginProcessor::updateFilters), for the shown values.
Coefficients EqCurve::shownCoefficients (int band) const
{
    double sampleRate = displaySampleRate();
    double gainDb = shown[band][GAIN];
    double freq = std::min ((double) shown[band][FREQ], 0.49 * sampleRate);
    double q = shown[band][Q];

    if (band == 0)
        return lowShelfCoefficients (gainDb, freq, q, sampleRate);
    if (band == NUM_BANDS - 1)
        return highShelfCoefficients (gainDb, freq, q, sampleRate);
    return peakingCoefficients (gainDb, freq, q, sampleRate);
}

// How much one band boosts or cuts at a frequency: |H(e^jw)| in dB, with
// H(z) = (b0 + b1 z^-1 + b2 z^-2) / (1 + a1 z^-1 + a2 z^-2).
double EqCurve::bandResponseDb (int band, double freq) const
{
    Coefficients c = shownCoefficients (band);
    double w = 2.0 * juce::MathConstants<double>::pi * freq / displaySampleRate();
    std::complex<double> z1 = std::polar (1.0, -w); // z^-1
    std::complex<double> z2 = z1 * z1;              // z^-2

    std::complex<double> numerator = c.b0 + c.b1 * z1 + c.b2 * z2;
    std::complex<double> denominator = 1.0 + c.a1 * z1 + c.a2 * z2;
    return 20.0 * std::log10 (std::abs (numerator) / std::abs (denominator));
}

// The bands run one after another, so their dB values add up.
double EqCurve::totalResponseDb (double freq) const
{
    double total = 0.0;
    for (int band = 0; band < NUM_BANDS; ++band)
        total += bandResponseDb (band, freq);
    return total;
}

//==============================================================================
// Spectrum analyzer

void EqCurve::updateSpectrum (AudioTap& tap, std::vector<float>& history, std::vector<float>& spectrumDb)
{
    // 1. take the new samples from the audio thread and keep the last FFT_SIZE of them
    bool anyNew = false;
    int count = tap.pull (incoming.data(), (int) incoming.size());
    while (count > 0)
    {
        anyNew = true;
        if (count >= FFT_SIZE)
        {
            std::copy (incoming.begin() + (count - FFT_SIZE), incoming.begin() + count, history.begin());
        }
        else
        {
            std::copy (history.begin() + count, history.end(), history.begin());
            std::copy (incoming.begin(), incoming.begin() + count, history.end() - count);
        }
        count = tap.pull (incoming.data(), (int) incoming.size());
    }

    // no audio (stopped): let the picture fade out
    if (! anyNew)
    {
        for (float& db : spectrumDb)
            db = std::max (SPECTRUM_BOTTOM_DB - 20.0f, db - 1.5f);
        return;
    }

    // 2. window + FFT -> the level of each frequency bin
    std::fill (fftData.begin(), fftData.end(), 0.0f);
    std::copy (history.begin(), history.end(), fftData.begin());
    window.multiplyWithWindowingTable (fftData.data(), (size_t) FFT_SIZE);
    fft.performFrequencyOnlyForwardTransform (fftData.data());

    // 3. to dB (a full-scale sine reads 0 dB), smoothed: rise fast, fall slowly
    for (size_t bin = 0; bin < spectrumDb.size(); ++bin)
    {
        float amplitude = fftData[bin] * 4.0f / (float) FFT_SIZE; // x2 one-sided, /0.5 Hann window
        float db = 20.0f * std::log10 (std::max (amplitude, 1e-7f));
        float& smoothed = spectrumDb[bin];
        smoothed = (db > smoothed) ? 0.5f * db + 0.5f * smoothed : 0.85f * smoothed + 0.15f * db;
    }
}

juce::Path EqCurve::spectrumPath (const std::vector<float>& spectrumDb) const
{
    juce::Rectangle<float> area = plotArea();
    double binsPerHz = FFT_SIZE / displaySampleRate();

    juce::Path path;
    path.startNewSubPath (area.getX(), area.getBottom());
    for (float x = area.getX(); x <= area.getRight(); x += 2.0f)
    {
        // the level at this pixel's frequency, between the two nearest bins
        double bin = xToFreq (x) * binsPerHz;
        size_t lower = std::min ((size_t) bin, spectrumDb.size() - 2);
        double fraction = juce::jlimit (0.0, 1.0, bin - (double) lower);
        double db = spectrumDb[lower] + (spectrumDb[lower + 1] - spectrumDb[lower]) * fraction;

        float y = juce::jmap ((float) db, SPECTRUM_BOTTOM_DB, SPECTRUM_TOP_DB, area.getBottom(), area.getY());
        path.lineTo (x, juce::jlimit (area.getY(), area.getBottom(), y));
    }
    path.lineTo (area.getRight(), area.getBottom());
    path.closeSubPath();
    return path;
}

void EqCurve::timerCallback()
{
    updateShownValues();
    updateSpectrum (processorRef.inputTap, inputHistory, inputSpectrumDb);
    updateSpectrum (processorRef.outputTap, outputHistory, outputSpectrumDb);
    repaint();
}

//==============================================================================
// Coordinates

juce::Rectangle<float> EqCurve::plotArea() const
{
    // room on the left for the dB labels and at the bottom for the frequency labels
    return getLocalBounds().toFloat().withTrimmedLeft (34.0f).withTrimmedBottom (20.0f).withTrimmedTop (4.0f).withTrimmedRight (6.0f);
}

float EqCurve::freqToX (double freq) const
{
    juce::Rectangle<float> area = plotArea();
    double position = std::log (freq / MIN_FREQ) / std::log (MAX_FREQ / MIN_FREQ);
    return area.getX() + (float) position * area.getWidth();
}

double EqCurve::xToFreq (float x) const
{
    juce::Rectangle<float> area = plotArea();
    double position = (x - area.getX()) / area.getWidth();
    return MIN_FREQ * std::pow (MAX_FREQ / MIN_FREQ, position);
}

float EqCurve::gainToY (double gainDb) const
{
    juce::Rectangle<float> area = plotArea();
    return juce::jmap ((float) gainDb, (float) -GAIN_RANGE_DB, (float) GAIN_RANGE_DB, area.getBottom(), area.getY());
}

double EqCurve::yToGain (float y) const
{
    juce::Rectangle<float> area = plotArea();
    return juce::jmap (y, area.getBottom(), area.getY(), (float) -GAIN_RANGE_DB, (float) GAIN_RANGE_DB);
}

juce::Point<float> EqCurve::nodePosition (int band) const
{
    return { freqToX (shown[band][FREQ]), gainToY (shown[band][GAIN]) };
}

int EqCurve::findNode (juce::Point<float> position) const
{
    int nearest = -1;
    float nearestDistance = GRAB_DISTANCE;
    for (int band = 0; band < NUM_BANDS; ++band)
    {
        float distance = nodePosition (band).getDistanceFrom (position);
        if (distance < nearestDistance)
        {
            nearestDistance = distance;
            nearest = band;
        }
    }
    return nearest;
}

//==============================================================================
// Drawing

void EqCurve::paint (juce::Graphics& g)
{
    juce::Rectangle<float> area = plotArea();

    g.setColour (juce::Colour (0xff15191d));
    g.fillRoundedRectangle (area, 4.0f);

    // grid: frequencies and dB
    g.setFont (juce::FontOptions (11.0f));
    const double gridFreqs[] = { 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000 };
    for (double freq : gridFreqs)
    {
        float x = freqToX (freq);
        g.setColour (juce::Colours::white.withAlpha (0.07f));
        g.drawVerticalLine (juce::roundToInt (x), area.getY(), area.getBottom());
        g.setColour (juce::Colours::white.withAlpha (0.45f));
        juce::String label = freq >= 1000 ? juce::String ((int) (freq / 1000)) + "k" : juce::String ((int) freq);
        g.drawText (label, juce::Rectangle<float> (x - 20.0f, area.getBottom() + 3.0f, 40.0f, 14.0f), juce::Justification::centred);
    }
    for (int db = -24; db <= 24; db += 6)
    {
        float y = gainToY (db);
        g.setColour (juce::Colours::white.withAlpha (db == 0 ? 0.2f : 0.07f));
        g.drawHorizontalLine (juce::roundToInt (y), area.getX(), area.getRight());
        g.setColour (juce::Colours::white.withAlpha (0.45f));
        g.drawText ((db > 0 ? "+" : "") + juce::String (db), juce::Rectangle<float> (0.0f, y - 7.0f, 30.0f, 14.0f), juce::Justification::centredRight);
    }

    // the audio: grey going in, blue coming out
    g.saveState();
    g.reduceClipRegion (area.toNearestInt());
    g.setColour (juce::Colours::white.withAlpha (0.10f));
    g.fillPath (spectrumPath (inputSpectrumDb));
    juce::Path output = spectrumPath (outputSpectrumDb);
    g.setColour (juce::Colour (0xff4aa3ff).withAlpha (0.22f));
    g.fillPath (output);
    g.setColour (juce::Colour (0xff4aa3ff).withAlpha (0.45f));
    g.strokePath (output, juce::PathStrokeType (1.0f));

    // the active band on its own, filled, so its width (Q) is visible
    int active = selected >= 0 ? selected : hovered;
    if (active >= 0)
    {
        juce::Path bandShape;
        float zeroY = gainToY (0.0);
        bandShape.startNewSubPath (area.getX(), zeroY);
        for (float x = area.getX(); x <= area.getRight(); x += 2.0f)
            bandShape.lineTo (x, gainToY (bandResponseDb (active, xToFreq (x))));
        bandShape.lineTo (area.getRight(), zeroY);
        bandShape.closeSubPath();
        g.setColour (bandColour (active).withAlpha (0.25f));
        g.fillPath (bandShape);
    }

    // the curve: all 6 bands together
    juce::Path curve;
    for (float x = area.getX(); x <= area.getRight(); x += 1.0f)
    {
        float y = juce::jlimit (area.getY(), area.getBottom(), gainToY (totalResponseDb (xToFreq (x))));
        if (x <= area.getX())
            curve.startNewSubPath (x, y);
        else
            curve.lineTo (x, y);
    }
    g.setColour (juce::Colours::white.withAlpha (0.9f));
    g.strokePath (curve, juce::PathStrokeType (2.0f));
    g.restoreState();

    // the dots
    for (int band = 0; band < NUM_BANDS; ++band)
    {
        juce::Point<float> centre = nodePosition (band);
        centre.y = juce::jlimit (area.getY(), area.getBottom(), centre.y);
        bool isActive = (band == active);
        float radius = isActive ? NODE_RADIUS + 2.0f : NODE_RADIUS;

        g.setColour (bandColour (band));
        g.fillEllipse (centre.x - radius, centre.y - radius, radius * 2.0f, radius * 2.0f);
        g.setColour (isActive ? juce::Colours::white : juce::Colours::black.withAlpha (0.5f));
        g.drawEllipse (centre.x - radius, centre.y - radius, radius * 2.0f, radius * 2.0f, isActive ? 2.0f : 1.0f);
    }

    // readout of the active band, or a hint
    juce::String text;
    if (active >= 0)
    {
        float gain = shown[active][GAIN];
        text = juce::String (BAND_NAMES[active]) + "    " + formatFreq (shown[active][FREQ]) + "    "
               + (gain >= 0.0f ? "+" : "") + juce::String (gain, 1) + " dB    Q " + juce::String (shown[active][Q], 2);
    }
    else
    {
        text = "drag a dot: sideways = frequency, up/down = gain, scroll = width (Q), double-click = 0 dB";
    }
    g.setFont (juce::FontOptions (13.0f));
    g.setColour (juce::Colours::white.withAlpha (active >= 0 ? 0.9f : 0.4f));
    g.drawText (text, area.reduced (10.0f, 6.0f).removeFromTop (18.0f), juce::Justification::topLeft);
}

//==============================================================================
// Mouse

void EqCurve::setParameter (int band, int knob, float value)
{
    juce::RangedAudioParameter* parameter = parameters[band][knob];
    parameter->setValueNotifyingHost (parameter->convertTo0to1 (value)); // out-of-range values are clamped
}

void EqCurve::mouseMove (const juce::MouseEvent& event)
{
    hovered = findNode (event.position);
}

void EqCurve::mouseExit (const juce::MouseEvent&)
{
    hovered = -1;
}

void EqCurve::mouseDown (const juce::MouseEvent& event)
{
    selected = findNode (event.position);
    if (selected < 0)
        return;

    dragging = true;
    gliding = false;
    dragStartQ = parameters[selected][Q]->convertFrom0to1 (parameters[selected][Q]->getValue());
    for (int k = 0; k < 3; ++k)
        parameters[selected][k]->beginChangeGesture(); // tells the DAW a knob is being held
}

void EqCurve::mouseDrag (const juce::MouseEvent& event)
{
    if (! dragging)
        return;

    if (event.mods.isAltDown())
    {
        // option + drag up/down: narrower/wider (relative to where the drag started)
        float dy = event.position.y - event.getMouseDownPosition().toFloat().y;
        setParameter (selected, Q, dragStartQ * std::exp (-dy * 0.01f));
        return;
    }

    setParameter (selected, FREQ, (float) xToFreq (event.position.x));
    setParameter (selected, GAIN, (float) yToGain (event.position.y));
}

void EqCurve::mouseUp (const juce::MouseEvent&)
{
    if (dragging)
        for (int k = 0; k < 3; ++k)
            parameters[selected][k]->endChangeGesture();
    dragging = false;
}

void EqCurve::mouseDoubleClick (const juce::MouseEvent& event)
{
    int band = findNode (event.position);
    if (band < 0)
        return;

    parameters[band][GAIN]->beginChangeGesture();
    setParameter (band, GAIN, 0.0f);
    parameters[band][GAIN]->endChangeGesture();
}

void EqCurve::mouseWheelMove (const juce::MouseEvent& event, const juce::MouseWheelDetails& wheel)
{
    int band = findNode (event.position);
    if (band < 0)
        band = selected;
    if (band < 0)
        return;

    // scroll up = narrower (higher Q), scroll down = wider
    gliding = false;
    float q = parameters[band][Q]->convertFrom0to1 (parameters[band][Q]->getValue());
    parameters[band][Q]->beginChangeGesture();
    setParameter (band, Q, q * std::exp (wheel.deltaY * 1.5f));
    parameters[band][Q]->endChangeGesture();
}
