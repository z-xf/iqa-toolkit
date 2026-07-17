function y = pdf(distribution, x, location, scale)
% Minimal density helper required by the protected PPPC reference function.
% It avoids a dependency on Statistics and Machine Learning Toolbox.

name = lower(strrep(char(distribution), ' ', ''));
switch name
    case {'extremevalue', 'ev'}
        z = (x - location) ./ scale;
        y = exp(z - exp(z)) ./ scale;
    case {'normal', 'gaussian'}
        z = (x - location) ./ scale;
        y = exp(-0.5 .* z .^ 2) ./ (sqrt(2 .* pi) .* scale);
    otherwise
        error('iqa:UnsupportedDistribution', ...
            'The bundled PPPC pdf helper does not support distribution: %s', ...
            char(distribution));
end
end
